# How Low Rank teaches

The goal is the most ability per minute. Here is what that means in practice, what the evidence is, and where the evidence ends.

## 1. Compress the subject before teaching it

Deep learning has many names for few ideas. Attention, LoRA, a word embedding and a convolution all reuse the weighted sum. So the curriculum is a matrix: 26 ideas as rows, 15 territories as columns, 159 filled cells. A row is taught properly **once**, in the place where it is simplest. Every later cell is taught as a *difference*: "you know this, and here is the new job it does".

The product is named after this claim. A large matrix with few independent rows has low rank.

This is a design decision, not a tested result. It rests on the general finding that new material is easier to learn when it attaches to what is known.

## 2. Try first, then explain

Sessions open with a prediction, a small calculation or code to run, and explain after you have committed to an answer. Every wrong option has its own answer, because it is a specific misconception.

*Evidence:* A meta-analysis of 53 studies with 166 comparisons found that problem solving before instruction beats the usual order, with an average effect of g = 0.36 (Sinha and Kapur 2021). The effect depends on the design: it needs feedback that builds on the attempt.

## 3. Remove help as skill grows

Each skill has a ladder: predict, fill the gaps, one part, from scratch, with PyTorch, find the bug, make it fast, combine, no help. The app picks the rung from your estimate. Its target load is `2 + 6 × skill`, on a scale from 2 to 10.

*Evidence:* Guidance that helps beginners slows down experts, known as the expertise reversal effect. Predicting before running and modifying before making was tested with 493 students in 13 schools, who did better than the comparison group (PRIMM). Rearranging given lines of code reaches similar learning in less time than writing it (Parsons problems), so the app uses it early in a topic.

## 4. Recall, spaced

Topics you have met return as short questions with three choices, and "I do not know" is always allowed. The full answer follows every choice. The interval comes from FSRS-5, which models how fast *you* forget each one, and asks when recall probability falls to 90%.

*Evidence:* Practice testing and distributed practice are the two techniques that the review by Dunlosky and colleagues (2013) rates highest. The FSRS weights are the published defaults and are not fitted to you.

## 5. Mix ideas, not only topics

Neighbours in a block come from different ideas on purpose. You then have to choose the method, not only apply it.

*Evidence:* In a randomised trial with 54 classes, interleaved mathematics practice led to 61% on a delayed test against 38% for blocked practice (Rohrer and colleagues). It feels harder while you do it.

## 6. Measure four abilities, not one score

For every topic the app tracks four abilities: **explain** it, **derive** its shapes and maths, **build** it, **fix** it. "You can explain attention, but you cannot build it yet" leads to an exercise, not to another lesson.

- Each result moves the estimate by `w / (w + min(n, 2))` of the distance, so early evidence counts a lot and later evidence corrects.
- Hints, a revealed solution and repeated attempts lower the weight of a solved problem.
- Heat in the matrix is ability × probability of recall. It cools when you stay away. This is information, not a penalty.
- Mistakes carry one of 15 tags. When three recent mistakes share a tag, the next exercise trains that tag.

The formulas are simple on purpose. They have been tested for sane behaviour, not calibrated on real learners.

## 7. Skip what you know

At the start you may claim territories. A claim is **tested, not trusted**: one question per claimed topic arrives over the following days, and a miss withdraws the claim. Every topic also offers its hardest problem as a shortcut.

A goal (language models, generation, systems, research) selects the topics it needs plus all their prerequisites, and hides the rest.

## 8. Connect mathematics, shapes, code and hardware

A session on one idea shows the formula, the shapes, a program that runs, and the cost in memory and operations, one after the other or side by side. Axis letters have fixed colours everywhere, so `T` in the formula and `T` in the code look like the same thing, which they are.

## 9. Read papers by doing them

A paper mission follows the three-pass method of Keshav, but each pass ends in work: predict the result, find the missing idea, implement the core, run a reduced experiment, criticise the evidence, change one thing.

## 10. What the app does not do

No points, levels, badges, leaderboards, streaks, or messages that ask you to come back. Time spent is shown on one page and counts for nothing. If the plan for today is finished, the app says so.

## What is not known

- No study has been run on this app. The claims above concern the techniques, mostly in schools and universities, mostly in mathematics and programming.
- I worked from summaries, abstracts and web pages of these sources and did not read every full paper.
- The minutes given for sessions and problems are estimates by the authors, not measurements.

## Sources

- Dunlosky, J. (2013). *Strengthening the Student Toolbox.* https://www.aft.org/ae/fall2013/dunlosky
- Sinha, T. and Kapur, M. (2021). *When Problem Solving Followed by Instruction Works.* https://research-collection.ethz.ch/handle/20.500.11850/492056
- Expertise reversal effect, overview: https://en.wikipedia.org/wiki/Expertise_reversal_effect
- Sentance, S., Waite, J. and Kallia, M. (2019). *PRIMM.* https://qmro.qmul.ac.uk/xmlui/handle/123456789/57800
- Hou, Ericson, Wang and colleagues on Parsons problems: https://www2.eecs.berkeley.edu/Pubs/TechRpts/2020/EECS-2020-88.html
- Rohrer, D. and colleagues, interleaved mathematics practice: https://ies.ed.gov/use-work/awards/efficacy-study-interleaved-mathematics-practice
- FSRS algorithm: https://expertium.github.io/Algorithm.html
- Keshav, S. *How to Read a Paper*: https://www.cs.princeton.edu/courses/archive/fall10/cos597B/papers/howtoread-keshav.pdf
- Course outline consulted for scope: Stanford CS336, https://cs336.stanford.edu
