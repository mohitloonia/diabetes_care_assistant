// The four shapes of the Home banner. Each shape is a list of dots.
// For every dot we choose a place (x, y, z), the direction it faces (needed for light and shadow) and a colour.

const DOTS = 46000; // the same for every shape, so each dot has a place to go when the shape changes
const TURN = 2 * Math.PI;

const random = (low = 0, high = 1) => low + Math.random() * (high - low);
const limit = (value) => Math.min(1, Math.max(0, value)); // keep a number between 0 and 1
const color = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255); // "#FF0000" -> [1, 0, 0]
const mix = (a, b, share) => a.map((value, i) => value + (b[i] - value) * share); // share 0 = a, share 1 = b
const WHITE = [1, 1, 1];

// Call makeDot() once for every dot. "part" goes from 0 to 1, so a shape can give each part its share of the dots.
function makeShape(makeDot) {
  const shape = { place: new Float32Array(DOTS * 3), facing: new Float32Array(DOTS * 3), color: new Float32Array(DOTS * 3) };
  for (let i = 0; i < DOTS; i++) {
    const [place, facing, dotColor] = makeDot(i / DOTS);
    const brightness = random(0.88, 1.1); // small differences make the dots visible
    shape.place.set(place, i * 3);
    shape.facing.set(facing, i * 3);
    shape.color.set(dotColor.map((value) => value * brightness), i * 3);
  }
  return shape;
}

// Spin an outline in a circle, like clay on a potter's wheel, and pick random dots on the surface.
// Wider parts have more surface, so they get more dots.
function spinOutline(outline) {
  const total = [0];
  for (let i = 1; i < outline.length; i++) {
    const [r1, y1] = outline[i - 1], [r2, y2] = outline[i];
    total.push(total[i - 1] + Math.hypot(r2 - r1, y2 - y1) * (r1 + r2));
  }
  return () => {
    const pick = random(0, total[total.length - 1]);
    const i = Math.max(1, total.findIndex((value) => value >= pick));
    const [r1, y1] = outline[i - 1], [r2, y2] = outline[i];
    const share = (pick - total[i - 1]) / (total[i] - total[i - 1]);
    const r = r1 + (r2 - r1) * share, angle = random(0, TURN), length = Math.hypot(r2 - r1, y2 - y1);
    const outwards = (y2 - y1) / length;
    return [[r * Math.cos(angle), y1 + (y2 - y1) * share, r * Math.sin(angle)],
            [outwards * Math.cos(angle), (r1 - r2) / length, outwards * Math.sin(angle)]];
  };
}

function bloodDrop() { // Risk
  const outline = Array.from({ length: 61 }, (_, i) => {
    const t = Math.PI * (1 - i / 60); // from the round bottom to the tip
    return [1.18 * Math.sin(t) * Math.sin(t / 2) ** 1.6, 1.5 * Math.cos(t)];
  });
  const surface = spinOutline(outline), dark = color("#8E0F2C"), light = color("#F0435A");
  return makeShape(() => {
    const [place, facing] = surface();
    return [place, facing, mix(dark, light, limit((place[1] + 1.5) / 2.4 + random(-0.15, 0.15)))];
  });
}

// A direction from the centre of the eye. fromFront: 0 is the middle of the pupil, PI is the back of the eye.
const eyeDirection = (fromFront, around) =>
  [Math.sin(fromFront) * Math.cos(around), Math.sin(fromFront) * Math.sin(around), Math.cos(fromFront)];

// Blood vessels start at the nerve at the back, wander forwards and split into thinner ones.
function eyeVessels() {
  const points = [];
  const grow = (fromFront, around, bend, steps, level) => {
    for (let i = 0; i < steps && fromFront > 0.72; i++) {
      points.push([fromFront, around, level]);
      fromFront -= 0.017;
      around += bend * 0.02 + random(-0.045, 0.045);
      if (level < 3 && i > 10 && random() < 0.045) grow(fromFront, around, bend + random(-1.6, 1.6), (steps - i) * 0.8, level + 1);
    }
  };
  for (let i = 0; i < 11; i++) grow(Math.PI - 0.22, (i * TURN) / 11, random(-0.6, 0.6), 140, 0);
  return points;
}

function eye() { // Eyes
  const RADIUS = 1.4, vessels = eyeVessels();
  const vesselColors = ["#A3122B", "#C2273B", "#D8505A", "#E07A7A"].map(color);
  const white = color("#FBF6F0"), pink = color("#F3C9BD"), black = color("#0B0B0D");
  const amber = color("#C9741F"), yellow = color("#F0B04A"), brown = color("#5A2A0E");

  const eyeColor = (fromFront, around) => {
    if (fromFront < 0.21) return black; // the pupil
    if (fromFront < 0.55) { // the iris, with thin lines that point outwards
      const share = (fromFront - 0.21) / 0.34, line = 0.5 + 0.5 * Math.sin(around * 46 + Math.sin(around * 9) * 3);
      return mix(mix(amber, yellow, line * (1 - share)), brown, share ** 3 * 0.8);
    }
    return fromFront < 0.6 ? brown : mix(white, pink, limit((fromFront - 1) / 2.1));
  };

  return makeShape((part) => {
    if (part < 0.05) { // the nerve that goes to the brain
      const angle = random(0, TURN), facing = [Math.cos(angle), Math.sin(angle), 0];
      return [[facing[0] * 0.24, facing[1] * 0.24, random(-2.07, -1.32)], facing, mix(color("#F0C27A"), color("#D9975A"), random())];
    }
    if (part < 0.22) {
      const [fromFront, around, level] = vessels[Math.floor(random(0, vessels.length))];
      const facing = eyeDirection(fromFront, around), width = 0.009 * (3 - level);
      return [facing.map((value) => value * RADIUS * 1.012 + random(-width, width)), facing, vesselColors[level]];
    }
    // 18% of the dots go to the pupil and iris, so they look sharp; the rest cover the whole eye.
    const fromFront = part < 0.4 ? 0.62 * Math.sqrt(random()) : Math.acos(random(-1, 0.82));
    const around = random(0, TURN), facing = eyeDirection(fromFront, around);
    return [facing.map((value) => value * RADIUS), facing, eyeColor(fromFront, around)];
  });
}

function thali() { // Food
  const UP = [0, 1, 0], steel = color("#B9C4C8"), shine = color("#F2F6F7");
  const plate = spinOutline([[0, 0], [1.5, 0], [1.72, 0.2], [1.8, 0.2]]);
  const bowl = spinOutline([[0.3, 0.03], [0.43, 0.38], [0.48, 0.38]]);
  const bowls = [[-0.88, -0.62, color("#F2AE12")], [0.04, -1, color("#3F8F2A")], [0.94, -0.6, color("#C9401B")]]; // dal, sabzi, curry
  const inCircle = (radius) => { // a random dot in a flat circle
    const r = radius * Math.sqrt(random()), angle = random(0, TURN);
    return [r * Math.cos(angle), r * Math.sin(angle)];
  };

  return makeShape((part) => {
    if (part < 0.34) {
      const [place, facing] = plate();
      return [place, [-facing[0], Math.abs(facing[1]), -facing[2]], mix(steel, shine, random(0, 0.6))];
    }
    if (part < 0.72) {
      const [x, z, food] = bowls[Math.floor(random(0, 3))];
      if (random() < 0.45) { // the food in the bowl
        const [dx, dz] = inCircle(0.42);
        return [[x + dx, 0.32 + random(0, 0.03), z + dz], UP, mix(food, WHITE, random(0, 0.2))];
      }
      const [place, facing] = bowl();
      return [[place[0] + x, place[1], place[2] + z], facing, mix(steel, shine, random(0.1, 0.8))];
    }
    if (part < 0.86) { // the roti, with brown spots
      const [x, z] = inCircle(0.68);
      const spot = Math.sin(x * 9 + 1) * Math.sin(z * 11) + Math.sin(x * 17) * Math.cos(z * 6) > 0.85;
      return [[x - 0.52, 0.1, z + 0.62], UP, spot ? color("#8A5526") : mix(color("#E9BE7E"), color("#D9A35C"), random())];
    }
    const angle = random(0, TURN), y = random(), r = Math.sqrt(1 - y * y); // the rice: half a ball
    const facing = [r * Math.cos(angle), y, r * Math.sin(angle)], size = random(0.47, 0.53);
    return [[facing[0] * size + 0.78, y * size * 0.75, facing[2] * size + 0.55], facing, mix(WHITE, color("#EADFC6"), random())];
  });
}

function chatBubble() { // Ask
  const WIDTH = 1.5, HEIGHT = 1, CORNER = 0.42, DEPTH = 0.3, dark = color("#4A40D4"), light = color("#8A82FF");
  const isInside = (x, y) => {
    const overX = Math.max(0, Math.abs(x) - WIDTH + CORNER), overY = Math.max(0, Math.abs(y) - HEIGHT + CORNER);
    const inBox = Math.hypot(overX, overY) <= CORNER; // a box with round corners
    const inTail = y > -1.5 && y < -HEIGHT + 0.1 && x > -1 && x < -0.95 + (y + 1.5) * 1.25;
    return inBox || inTail;
  };

  return makeShape((part) => {
    if (part < 0.16) { // the three white dots
      const angle = random(0, TURN), up = random(-1, 1), r = Math.sqrt(1 - up * up);
      const facing = [r * Math.cos(angle), up, Math.abs(r * Math.sin(angle))], middle = (Math.floor(random(0, 3)) - 1) * 0.65;
      return [[middle + facing[0] * 0.21, up * 0.21, DEPTH + facing[2] * 0.16], facing, WHITE];
    }
    if (part < 0.36) { // the edge: walk outwards from the middle (or from the tail) until we leave the bubble
      const angle = random(0, TURN), dx = Math.cos(angle), dy = Math.sin(angle);
      let [x, y] = random() < 0.12 ? [-0.85, -1.1] : [0, 0];
      while (isInside(x, y)) { x += dx * 0.02; y += dy * 0.02; }
      return [[x, y, random(-DEPTH, DEPTH)], [dx, dy, 0], mix(dark, light, random(0, 0.5))];
    }
    let x, y; // the front and the back: try random places until one is inside
    do { x = random(-WIDTH, WIDTH); y = random(-1.5, HEIGHT); } while (!isInside(x, y));
    const side = random() < 0.72 ? 1 : -1;
    return [[x, y, side * DEPTH], [0, 0, side], mix(dark, light, limit((y + 1) / 2 + random(-0.2, 0.2)))];
  });
}
