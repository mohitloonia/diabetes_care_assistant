// The 3D Home page: thousands of dots that fly apart and build the next tool's shape.
// show_banner() in streamlit_app.py joins shapes.js and this file, because Streamlit takes one script.
// Three.js is a free 3D library. The version is fixed, so an update can't change or break the page.
const THREE_URL = "https://cdn.jsdelivr.net/npm/three@0.184.0/build/three.module.min.js";

// The four shapes. tilt: how far the shape leans towards us. swing: how far it turns left and right (0 = all the way round).
const SHAPES = {
  risk: { make: bloodDrop, tilt: 0, swing: 0.5 },
  eyes: { make: eye, tilt: 0.05, swing: 0.75 },
  food: { make: thali, tilt: 0.85, swing: 0 },
  ask: { make: chatBubble, tilt: 0, swing: 0.5 },
};
const CHANGE_SECONDS = 1.7; // how long the dots take to build the next shape
const SHOW_SECONDS = 7; // how long a shape stays before the next one, until the visitor points at a card

// This small program runs on the graphics chip, once for every dot, each time the picture is drawn.
const DOT_PLACE = `
  attribute vec3 nextPlace, facing, nextFacing, dotColor, nextColor, luck; // luck: three random numbers per dot
  uniform float change, time, size; // change: 0 = the old shape, 1 = the new shape
  varying vec3 shownColor;
  void main() {
    float moved = smoothstep(0.0, 1.0, clamp(change * 1.6 - luck.x * 0.6, 0.0, 1.0)); // some dots leave later
    float flying = sin(moved * 3.14159); // 0 at the start and the end, 1 halfway
    vec3 face = normalize(mix(facing, nextFacing, moved) + 0.0001);
    vec3 spot = mix(position, nextPlace, moved) + ((luck * 2.0 - 1.0) * 1.1 + face * 0.5) * flying;

    float dust = step(0.965, luck.y); // about 3 dots in 100 drift away from the shape, again and again
    float age = fract(time * 0.09 + luck.z);
    spot += dust * age * (face * 1.1 + luck * 0.25);

    vec3 seen = normalize(normalMatrix * face), lamp = normalize(vec3(-0.5, 0.7, 0.75));
    float light = max(dot(seen, lamp), 0.0);
    float shine = pow(max(reflect(-lamp, seen).z, 0.0), 22.0);
    shownColor = mix(dotColor, nextColor, moved) * (0.56 + 0.6 * light) + shine * 0.45;

    float front = max(smoothstep(-0.2, 0.05, seen.z), flying); // hide dots on the far side
    vec4 view = modelViewMatrix * vec4(spot, 1.0);
    gl_Position = projectionMatrix * view;
    gl_PointSize = size * (0.75 + 0.5 * luck.z) * mix(front, 0.8 - 0.6 * age, dust) / -view.z; // far away = smaller
  }`;
const DOT_COLOR = `
  varying vec3 shownColor;
  void main() {
    if (length(gl_PointCoord - 0.5) > 0.5) discard; // cut the square dot into a round one
    gl_FragColor = vec4(shownColor, 1.0);
  }`;

const running = new WeakMap(); // one 3D scene per banner, even if Streamlit calls the function below again
const made = {}; // each shape is made once, when it is first needed

// Streamlit calls this function when the banner appears and when the app changes between light and dark mode.
// It calls the function we return when the visitor leaves the Home page.
export default function (component) {
  const root = component.parentElement;
  if (!running.has(root)) running.set(root, startBanner(root, component.data, component.setTriggerValue));
  setColors(root);
  return () => {
    running.get(root)?.();
    running.delete(root);
  };
}

function setColors(root) { // the app is in dark mode when its background colour is darker than middle grey
  const background = getComputedStyle(root.host).getPropertyValue("--st-background-color").trim();
  const [red, green, blue] = color(background);
  root.querySelector("#stage").classList.toggle("dark", (red + green + blue) / 3 < 0.5);
}

// Streamlit keeps pages in a narrow column. Move and stretch the stage, so it covers the whole page behind the menu.
function fillPage(stage, page) {
  const width = page.clientWidth, smallest = width <= 560 ? 800 : width <= 900 ? 780 : 540; // everything must fit
  const now = stage.getBoundingClientRect(), goal = page.getBoundingClientRect();
  stage.style.left = `${stage.offsetLeft + goal.left - now.left}px`;
  stage.style.top = `${stage.offsetTop + goal.top - page.scrollTop - now.top}px`;
  stage.style.width = `${width}px`;
  stage.style.height = `${Math.max(smallest, page.clientHeight)}px`;
}

function startBanner(root, tools, tellPython) {
  const find = (id) => root.querySelector("#" + id);
  const page = root.host.closest('[data-testid="stMain"]'); // the part of Streamlit that scrolls
  let current = 0, closed = false, scene = null;

  const show = (index) => {
    current = index;
    for (const id of ["headline", "number", "meaning"]) find(id).textContent = tools[index][id];
    [...find("cards").children].forEach((card, i) => card.classList.toggle("shown", i === index));
    scene?.show(tools[index].page);
  };
  find("cards").replaceChildren(...tools.map((tool, index) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "card";
    card.innerHTML = `<img alt="" src="${tool.icon}"><strong>${tool.title}</strong><span>${tool.text}</span><em>${tool.button} →</em>`;
    card.onpointerenter = card.onfocus = () => { scene?.stopTour(); show(index); };
    card.onclick = () => tellPython("open", tool.page); // Python then opens that page
    return card;
  }));
  show(0);

  const watchPage = new ResizeObserver(() => fillPage(find("stage"), page));
  watchPage.observe(page);
  watchPage.observe(page.querySelector('[data-testid="stMainBlockContainer"]')); // the content above us can change too

  import(THREE_URL)
    .then((THREE) => {
      if (!closed) scene = drawScene(THREE, find, tools[current].page, () => show((current + 1) % tools.length));
    })
    .catch(() => { // no internet or no 3D support: show the normal banner; the cards still work
      find("canvas").hidden = find("pause").hidden = true;
      find("backup").hidden = false;
    });

  return () => {
    closed = true;
    watchPage.disconnect();
    scene?.close();
  };
}

function drawScene(THREE, find, firstPage, showNext) {
  // 1. The basics of a 3D scene: something to draw with, a scene and a camera.
  const stage = find("stage"), canvas = find("canvas"), pauseButton = find("pause");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2)); // sharper than this only costs battery
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(30, 1, 0.1, 50);
  camera.position.z = 10;

  // 2. The dots. Each one knows its place in the old shape and in the new shape.
  const dots = new THREE.BufferGeometry();
  const shapeOf = (page) => (made[page] ??= SHAPES[page].make());
  const fill = (names, shape) => ["place", "facing", "color"].forEach((part, i) => {
    dots.setAttribute(names[i], new THREE.BufferAttribute(shape[part], 3));
  });
  const OLD = ["position", "facing", "dotColor"], NEW = ["nextPlace", "nextFacing", "nextColor"];
  dots.setAttribute("luck", new THREE.BufferAttribute(Float32Array.from({ length: DOTS * 3 }, () => Math.random()), 3));
  const values = { change: { value: 1 }, time: { value: 0 }, size: { value: 1 } };
  const material = new THREE.ShaderMaterial({ uniforms: values, vertexShader: DOT_PLACE, fragmentShader: DOT_COLOR });
  const object = new THREE.Points(dots, material), holder = new THREE.Group();
  object.frustumCulled = false;
  holder.add(object); // the object turns, the holder leans
  scene.add(holder);

  let page = firstPage, waiting = null, tour = true, shownFor = 0;
  fill(OLD, shapeOf(page));
  fill(NEW, shapeOf(page));
  const changeTo = (next) => {
    fill(OLD, shapeOf(page));
    fill(NEW, shapeOf(next));
    page = next;
    shownFor = 0;
    values.change.value = paused ? 1 : 0; // when paused, show the new shape at once
    if (paused) { dragged = 0; holder.rotation.x = SHAPES[page].tilt; turn(); draw(); }
  };

  // 3. Turning: a slow swing, plus what the visitor does with the mouse or a finger.
  let paused = window.matchMedia("(prefers-reduced-motion: reduce)").matches; // the visitor turned animations off
  let visible = true, last = 0, dragged = 0, dragFrom = null;
  const mouse = { x: 0, target: 0 };
  const draw = () => renderer.render(scene, camera);
  const turn = () => {
    const { swing } = SHAPES[page], time = values.time.value;
    object.rotation.y = (swing ? swing * Math.sin(time * 0.55) : time * 0.35) + dragged + mouse.x * 0.3;
  };
  stage.onpointermove = (event) => {
    const box = stage.getBoundingClientRect();
    mouse.target = ((event.clientX - box.left) / box.width) * 2 - 1;
    if (dragFrom === null) return;
    dragged += (event.clientX - dragFrom) * 0.01;
    dragFrom = event.clientX;
    if (paused) { turn(); draw(); }
  };
  canvas.onpointerdown = (event) => { dragFrom = event.clientX; canvas.setPointerCapture(event.pointerId); };
  canvas.onpointerup = canvas.onpointercancel = () => { dragFrom = null; };

  // 4. Moving: about 60 times a second, move everything a little and draw the picture again.
  const move = (now) => {
    const seconds = Math.min((now - last) / 1000, 0.05); // no big jump after a pause
    last = now;
    values.time.value += seconds;
    shownFor += seconds;
    if (values.change.value < 1 && dragFrom === null) dragged -= dragged * seconds * 4; // a new shape faces the visitor again
    values.change.value = Math.min(1, values.change.value + seconds / CHANGE_SECONDS);
    if (values.change.value === 1 && waiting) {
      if (waiting !== page) changeTo(waiting);
      waiting = null;
    }
    holder.rotation.x += (SHAPES[page].tilt - holder.rotation.x) * seconds * 3;
    mouse.x += (mouse.target - mouse.x) * seconds * 4;
    turn();
    draw();
    if (tour && shownFor > SHOW_SECONDS) showNext();
  };
  const update = () => { // move only when it is wanted: not paused, and the banner is on the screen
    pauseButton.textContent = paused ? "Play" : "Pause";
    renderer.setAnimationLoop(paused || !visible ? null : move);
  };
  pauseButton.onclick = () => { paused = !paused; update(); };
  const watchVisible = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; update(); });
  watchVisible.observe(stage);

  // 5. Fit the picture to the banner whenever its size changes, for example when a phone is turned.
  const watchSize = new ResizeObserver(() => {
    const width = stage.clientWidth, height = stage.clientHeight;
    if (!width) return; // another page is open, so the banner has no size
    const phone = width <= 560; // the same limit as in banner.css
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();

    // The object goes in the free space: under the menu (on phones, under the words) and above the cards.
    const pixel = 5.36 / height; // how big one pixel is in the 3D scene: the camera sees 5.36 from top to bottom
    const above = phone ? 245 : 45, below = find("cards").offsetHeight + (phone ? 64 : 20), free = height - above - below;
    const scale = Math.min((free * 0.92) / 3.1, (width * (phone ? 0.85 : 0.36)) / 3.4) * pixel; // shapes are about 3 wide
    holder.scale.setScalar(scale);
    holder.position.set(phone ? 0 : width * 0.1 * pixel, ((below - above) / 2) * pixel, 0);
    values.size.value = height * scale * 0.074 * renderer.getPixelRatio(); // bigger object, bigger dots
    turn();
    draw();
  });
  watchSize.observe(stage);
  update();

  return {
    show: (next) => { if (values.change.value < 1) waiting = next; else if (next !== page) changeTo(next); },
    stopTour: () => { tour = false; },
    close: () => { // free the graphics memory
      renderer.setAnimationLoop(null);
      watchVisible.disconnect();
      watchSize.disconnect();
      [dots, material, renderer].forEach((item) => item.dispose());
    },
  };
}
