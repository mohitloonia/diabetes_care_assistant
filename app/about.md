This is a student portfolio project. It shows four small AI tools for diabetes care, and how well each one did in testing. The Risk and Eyes models were tested on data they did not learn from.

### Risk
**How it works:** an XGBoost model scores 13 survey answers. SHAP picks the answers that changed the score the most.

**Test result (34,422 people from a US survey, 2015):**
- **Recall 79.8%:** it flagged 4,203 of 5,265 people with diabetes and missed 1,062.
- **Precision 30.5%:** about 3 in 10 flagged people had diabetes. It also flagged 9,564 people without it and correctly cleared 19,593.

**Limits:** it has not been validated for people in India. The score is not a percentage chance of having diabetes.

### Eyes
**How it works:** an EfficientNet-B0 image model looks for signs of diabetic retinopathy. Grad-CAM marks the areas that raised the score.

**Test result (523 photos from an eye hospital in India):**
- **Recall 96.5%:** it flagged 195 of 202 eyes that needed an eye doctor and missed 7. In the app, 5 of those 7 get "No extra eye doctor visit suggested" and 2 get "Uncertain".
- **Precision 85.9%:** it also flagged 32 healthy or mild eyes and correctly cleared 289.

**Limits:** these numbers are slightly optimistic, because one setting was changed after seeing an earlier test result. Photos from other cameras were not tested.

### Food
**How it works:** it splits the text into foods and amounts, finds each food in the Indian Nutrient Databank (INDB), and calculates the carbs from its values.

**Test result (50 food names chosen by hand):** 32 matched the right food. For 17 it asked or said it did not know the food, although 6 of those are in the databank. 1 was counted although several kinds exist ("dhokla" is counted as plain dhokla).

**Limits:** recipes and serving sizes differ between homes. The databank has no raw fruit or plain milk.

### Ask
**How it works:** it finds the closest passages in three guideline documents. An AI model then writes an answer from those passages only, and a second check removes sentences the passages do not support.

**Test result (18 diabetes questions chosen by hand):** the best passage came from a correct document all 18 times. This tests the search, not the written answers, which were checked by reading a sample.

**Limits:** answers can be incomplete, and the AI can still misread a passage. Always open the sources.

### Safety choices
- The risk and eye models are set to catch more people who need a doctor, even if that means more false alarms.
- A result too close to call says "Uncertain" instead of guessing.
- Risk answers, photos, meals and questions are not saved by this website.

The code is on [GitHub](https://github.com/mohitloonia/diabetes_care_assistant).
