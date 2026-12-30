=== session first-function
title: Your first program is a neuron
teaches: compose.py view.py
minutes: 22
hook: No programming experience needed. In twenty minutes you will have written the small calculation that neural networks repeat billions of times.

--- text
A program is a list of instructions, carried out from top to bottom. A **variable** is a name for a value.

`x = 3` does not claim that x equals 3. It is an order: *store 3 under the name x*. `print(...)` shows a value on the screen. Anything after `#` is a note for people.

Run this. Then change a number and run it again.

--- code title="Names and values"
price = 4
count = 3
total = price * count      # * means multiply
print(total)
print(total / 2, total ** 2)   # ** means "to the power of"

--- predict
q: Read from top to bottom. What does this print?
```python
x = 2
y = x * 3
x = 10
print(y)
```
- [ ] 30 :: That would be true in a spreadsheet, where cells update by themselves. Python worked out `x * 3` once, when it reached that line, and stored the answer. | concept
- [x] 6 :: Right. `y` holds the number 6. It does not remember that it came from `x`.
- [ ] `x * 3` :: `y` stores the result of the calculation, not the recipe. Recipes come later in this session. | concept

--- text
A **list** holds many values in order: `scores = [70, 85, 90, 60]`.

`scores[0]` is the first item. Counting starts at **0**, because the number says how far to walk from the start. `scores[-1]` is the last item.

A **slice** takes a stretch: `scores[1:3]` starts at position 1 and stops *before* position 3. So its length is simply $3 - 1$.

--- predict
q: With `scores = [70, 85, 90, 60]`, what is `scores[1:3]`?
- [ ] `[70, 85, 90]` :: This counts from 1 and includes the end. Python counts from 0 and leaves the end out. | index
- [ ] `[85, 90, 60]` :: The start is right. The stop is not included, so position 3 (the 60) stays out. | index
- [x] `[85, 90]` :: Yes. Positions 1 and 2. Two items, because $3 - 1 = 2$.

--- fill
q: Complete the slices. Leaving out the start means "from the beginning", leaving out the stop means "to the end".
why: `x[:n]` and `x[n:]` split a list into two parts with nothing lost and nothing repeated. You will use exactly this to separate training data from test data.
data = [10, 20, 30, 40, 50]
first_two = data[:[[2]]]
the_rest = data[ [[2]]: ]
last = data[ [[-1||4]] ]
print(first_two, the_rest, last)

--- text
A computer earns its keep by repeating. A `for` **loop** runs the indented lines once for each item. The indentation (four spaces) is how Python knows what belongs to the loop.

`zip(a, b)` walks through two lists side by side. `total += 5` means "add 5 to whatever total holds now".

--- code title="A weighted sum, step by step"
inputs  = [1.0, 2.0, 3.0]
weights = [0.5, -1.0, 2.0]

total = 0
for x, w in zip(inputs, weights):
    total += x * w
    print('x =', x, '  w =', w, '  total so far =', total)
print('result', total)

--- bug
q: This should add up all the products, 0.5 - 2 + 6. It prints 6.0 instead. Tap the wrong line.
fix: total += x * w
why: `=` overwrites. Each turn of the loop threw away the previous total, so only the last product survived. `+=` keeps what was there and adds to it.
tag: logic
total = 0
for x, w in zip([1.0, 2.0, 3.0], [0.5, -1.0, 2.0]):
    total = x * w  #!
print(total)

--- text
You do not want to copy those lines every time. A **function** gives a recipe a name. `def` names it, the names in brackets are its inputs, and `return` hands back the answer.

Nothing happens when you define a function. It runs when you *call* it: `neuron([1, 2], [3, 4], 0)`.

--- parsons
q: Build a function that returns the weighted sum plus a bias, then call it. One line does not belong.
why: `return` sits after the loop, not inside it. A return inside the loop would leave the function after the first item. And `print` would only show the value. `return` hands it back, so other code can use it.
def neuron(inputs, weights, bias):
    total = bias
    for x, w in zip(inputs, weights):
        total += x * w
    return total
print(neuron([1, 2], [3, 4], 10))
#x         return total

--- number
q: What does that last line print?
answer: 21
why: The total starts at the bias, 10. Then $1\cdot 3$ makes 13, and $2\cdot 4$ makes 21. This really is an artificial neuron: weigh the inputs, add them, shift by a bias.

--- problem first-neuron

--- problem list-basics

=== session arrays-from-loops
title: One box of numbers instead of a loop
teaches: shape.py view.py mix.py
minutes: 24
hook: You can write a loop. Now learn to not need one. Arrays make code shorter, clearer and often a hundred times faster.

--- predict
q: A list is a container, not a row of numbers in the mathematical sense. So what is `[1, 2] * 2`?
- [ ] `[2, 4]` :: That is what you wanted. A list does not know that it holds numbers, so it cannot multiply them. | api
- [x] `[1, 2, 1, 2]` :: Yes. For a list, `* 2` means "twice as many items". You need a different object, one made for arithmetic.
- [ ] An error :: Reasonable, but Python finds a meaning: repeat the list. No error, just a wrong result, which is worse. | api

--- text
That object is the **array**. PyTorch calls it a **tensor**. `import torch` loads the library, and `torch.tensor([...])` turns lists into an array.

Every array has a **shape**: the length of each axis. Two students with three scores each make shape $(2, 3)$. Lists of lists become rows. The outermost list is axis 0.

--- code title="Arithmetic on whole arrays"
import torch
x = torch.tensor([[1., 2., 3.],
                  [4., 5., 6.]])    # 2 rows, 3 columns
print(x.shape)
print(x * 2)
print(x.sum(), x.sum(dim=0), x.sum(dim=1))

--- predict
q: Look at the output. `x` has shape $(2, 3)$. What does `dim=0` mean in `x.sum(dim=0)`?
- [ ] Sum each row, because rows come first :: The result has 3 numbers, one for each *column*. Rows were added to each other. | shape
- [x] Axis 0 is added away, so the 3 columns remain :: Exactly. The axis you name is the one that disappears: $(2, 3)$ becomes $(3)$.
- [ ] Keep axis 0 and sum the rest :: That is the opposite convention. In PyTorch and NumPy you name the axis to remove. | shape

--- shapes
q: Indexing uses one entry per axis, separated by commas. What shape is left?
why: A single number picks one place, so that axis vanishes. A slice keeps its axis, even when it is only one long. A lone `:` means "all of it".
x = torch.zeros(4, 6)
row = x[0] -> 6
col = x[:, 2] -> 4
block = x[1:3, :5] -> 2, 5
still_2d = x[0:1] -> 1, 6
some = x[[0, 3, 3]] -> 3, 6

--- text
What if the shapes differ? `x * 2` worked although 2 is not a $(2, 3)$ array. The small one was stretched. That is **broadcasting**, and it has one rule:

Line the shapes up **from the right**. Two axes fit if they are equal, or if one of them is 1. A missing axis counts as 1.

--- lab broadcast
Try `(2, 3)` with `(3)`, then `(2, 3)` with `(2)`. One fits, one does not. Repair the second by turning `(2)` into `(2, 1)`. Then find two shapes that both get stretched.

--- predict
q: `pred` has shape $(4, 1)$ and `target` has shape $(4)$. What is the shape of `pred - target`?
- [ ] $(4)$, four differences :: That is what the author meant. Align from the right: 1 meets 4, and nothing meets 4. Both stretch. | shape
- [ ] An error :: If only. The rule allows it, so the bug is silent. Your loss will look plausible and training will go nowhere. | shape
- [x] $(4, 4)$, every prediction minus every target :: Right. This is one of the most common silent bugs in deep learning. Check shapes before you subtract.

--- bug
q: Each row should be divided by its own sum. It runs, and the rows still do not add up to 1. Tap the wrong line.
fix: row_sums = x.sum(dim=1, keepdim=True)
why: The sums had shape $(3)$, which lines up with the *columns*. Row 0 was divided by three different sums. `keepdim=True` leaves shape $(3, 1)$, so each sum stays next to its own row. Because `x` is square, nothing warned you.
tag: shape
import torch
x = torch.tensor([[1., 1., 2.], [3., 3., 3.], [5., 0., 5.]])
row_sums = x.sum(dim=1)  #!
p = x / row_sums
print(p)
print(p.sum(dim=1))

--- code title="What the loop costs"
import torch, time
x, w = torch.randn(20000), torch.randn(20000)

t = time.perf_counter()
total = 0.0
for i in range(len(x)):
    total += x[i] * w[i]
loop = time.perf_counter() - t

t = time.perf_counter()
fast = (x * w).sum()
vec = time.perf_counter() - t
print('same answer:', abs(total - fast).item() < 0.01)
print('the array version is more than 20 times faster:', loop > 20 * vec)

--- text
The multiplications are the same. The overhead is not. In the loop, Python looks up names, checks types and builds a tiny tensor 20 000 times. The array version does that once, then runs compiled code over the whole block of memory.

So the habit to build is: describe what happens to the **whole array**, not to one element.

--- fill
q: Replace this loop by one line: count how many scores are above 50, then average only those.
why: A comparison gives an array of True and False. Summing it counts the True values. Using it as an index keeps only those places. No `if`, no loop.
import torch
scores = torch.tensor([40., 60., 80., 10.])
mask = scores > 50
count = mask.[[sum]]()
passed_mean = scores[ [[mask||scores > 50]] ].mean()
print(count, passed_mean)

--- problem standardize-columns

--- problem kill-the-loop

=== session objects-and-dice
title: Dice that remember, tests that do not trust you
teaches: sample.py measure.py
minutes: 24
hook: Networks start random, data is shuffled, and still an experiment has to be repeatable. Then: how do you test code when you do not know the right answer?

--- predict
q: `torch.manual_seed(0)` is on line 1. Then `a = torch.rand(1)` and `b = torch.rand(1)`. You run the whole program twice. What is true?
- [ ] `a` equals `b`, because the seed is fixed :: The seed fixes the whole *sequence*, not one number. The second call moves on to the next entry. | concept
- [x] `a` and `b` differ, but each is the same in both runs :: Yes. A computer's dice are a fixed list of numbers that only looks random. The seed chooses the list.
- [ ] Everything changes on every run :: That is what happens without a seed. | concept

--- text
Something must remember how far along the list we are. That is what an **object** is for: data, plus functions that use and change it. A **class** is the building plan.

`__init__` runs when you create the object. `self` means "this particular object". What you store on `self` is still there at the next call.

--- code title="Build your own dice"
class Dice:
    def __init__(self, seed):
        self.state = seed

    def roll(self):
        self.state = (1103515245 * self.state + 12345) % 2**31
        return self.state // 65536 % 6 + 1    # // divides and drops the rest, % is the remainder

a = Dice(seed=1)
b = Dice(seed=1)
print([a.roll() for _ in range(8)])     # a list built by a loop: 8 rolls
print([b.roll() for _ in range(3)])

--- predict node="compose.py"
q: `a` has now rolled 8 times and `b` 3 times. What does the next `b.roll()` give?
- [ ] The same as `a`'s 9th roll :: They share a class, not a state. Each object has its own `self.state`. | concept
- [x] The same as `a`'s 4th roll :: Yes. Two objects from one plan, each at its own place in the same sequence.
- [ ] Something nobody can predict :: Look at `roll`. It is plain arithmetic on the state. Pseudorandom means predictable if you know the state. | concept

--- fill node="compose.py"
q: A neural network layer is the same pattern: numbers to remember, and a function that uses them. `__call__` lets you use the object like a function.
why: `self.w` is stored once and reused on every call. Every layer in PyTorch is a class like this one, with a bit of extra bookkeeping.
class Neuron:
    def __init__(self, w, b):
        self.w = w
        [[self.b]] = b

    def __call__(self, x):
        return [[self]].w * x + self.b

n = Neuron(w=2, b=1)
print(n(10), n(0))

--- text
PyTorch's dice are an object too: `torch.Generator`. There is one global generator that everybody shares, and you can make private ones.

The four draws you need: `rand` (even between 0 and 1), `randn` (bell curve around 0), `randint` (whole numbers), and `randperm(n)` (0 to n-1 in random order, which is how data is shuffled).

--- code title="Shared dice and private dice"
import torch
torch.manual_seed(0)
first = torch.rand(2)

torch.manual_seed(0)
torch.rand(1)                    # someone adds a harmless line above yours
second = torch.rand(2)
print('shared, same numbers? ', torch.equal(first, second))

g = torch.Generator().manual_seed(0)
first = torch.rand(2, generator=g)
torch.rand(100)                  # any amount of other randomness
g.manual_seed(0)
print('private, same numbers?', torch.equal(first, torch.rand(2, generator=g)))

--- bug
q: Each training step should get fresh noise. Instead the same noise appears five times. Tap the wrong line.
fix: noise = torch.randn(3, generator=g)
why: The line built a new generator from the same seed at every step, so every step read the same first entries of the list. Seed **once**, outside the loop, and let the state move on.
tag: logic
import torch
g = torch.Generator().manual_seed(42)
seen = []
for step in range(5):
    noise = torch.randn(3, generator=torch.Generator().manual_seed(42))  #!
    seen.append(noise)
print(torch.stack(seen))

--- predict node="measure.py"
q: You wrote a function that turns scores into probabilities. For a random input you do *not* know the right output. What can you still check?
- [ ] Nothing, so test only small examples you can work out by hand :: Those are worth having. But a bug that needs a large or negative input will slip past. | concept
- [x] Facts that hold for every input: nothing negative, each row sums to 1, a higher score never gets a lower probability :: Yes. These are **invariants**. Random inputs plus invariants search for bugs that you did not imagine.
- [ ] That the output is the same as last week :: Useful as an alarm for changes. It also protects last week's bug. | concept

--- code title="Random inputs hunt the bug"
import torch

def to_probs(z):                     # looks right, and works on [1., 2., 3.]
    return z / z.sum(-1, keepdim=True)

def check(fn, trials=100):
    g = torch.Generator().manual_seed(0)
    for t in range(trials):
        z = torch.randn(4, 5, generator=g) * 3
        p = fn(z)
        if p.min() < 0:
            return f'trial {t}: negative probability {p.min():.2f}'   # {...} is filled in
        if not torch.allclose(p.sum(-1), torch.ones(4), atol=1e-4):
            return f'trial {t}: rows do not sum to 1'
    return 'passed'

print('tiny example:', to_probs(torch.tensor([1., 2., 3.])))
print('hand-made version:', check(to_probs))
print('torch softmax:    ', check(lambda z: z.softmax(-1)))   # lambda: a function without a name

--- reflect node="measure.py"
q: Your function shuffles a dataset `(X, y)`. Name two invariants to test, and one mistake they would catch.
model: Every original row appears exactly once, and each row still has its own label. The second catches the classic mistake: shuffling X and y with two different permutations. Shapes and losses look normal, and the model learns nothing.

--- problem layer-object

--- problem seeded-split

--- problem write-the-test

=== session finite-machine
title: Rounding, waiting and running out of memory
teaches: digits.py trade.py split.py
minutes: 24
hook: Mathematics has exact numbers, endless memory and no clock. Your computer has none of these. Three estimates tell you in advance what will go wrong.

--- predict
q: What does Python say to `0.1 + 0.2 == 0.3`?
- [ ] `True` :: It is true in mathematics. But 0.1 has no exact form in base 2, just as 1/3 has none in base 10. | numerics
- [x] `False` :: Right. Each number is rounded to the nearest one the computer can store, and the three roundings do not cancel.
- [ ] An error :: No error. It quietly gives the answer to a slightly different question. | numerics

--- lab floats
Set the number to 1 and flip the lowest bit: that step is the smallest possible change near 1. Now set it to 1000 and do the same. Does the step stay the same size, or does it grow with the number?

--- text
A float is scientific notation in base 2: a sign, a fixed number of digits, and an exponent. So the *relative* error is constant, and the absolute gap grows with the number.

`float32` keeps 24 binary digits, about 7 decimal ones. `float16` keeps 11, about 3 decimal ones. `float64`, Python's own type, keeps 53.

--- number
q: `float16` holds 11 binary digits, so it can count 1, 2, 3 and so on up to $2^{11}$ without a gap. What is the first whole number that it cannot store?
answer: 2049
why: $2^{11} = 2048$ still fits. 2049 needs a 12th digit, so the grid now moves in steps of 2: 2048, 2050, 2052. For `float32` the same happens after $2^{24} = 16\,777\,216$.

--- code title="Where adding does nothing"
import torch
for dtype, big in [(torch.float16, 2048.), (torch.float32, 16777216.)]:
    x = torch.tensor(big, dtype=dtype)
    print(dtype, ' big + 1 == big:', (x + 1 == x).item())

print('gap above 1 in float32:', torch.finfo(torch.float32).eps)
print(0.1 + 0.2 == 0.3, abs((0.1 + 0.2) - 0.3) < 1e-9)

--- text
Two habits follow. Never compare floats with `==`; ask whether they are *close*. And never add a tiny number to a huge one if you need the tiny one.

Now the second limit: time. You rarely need a stopwatch. Ask how the work **grows** when the input doubles.

--- predict node="trade.py"
q: A function compares every item with every other item. 1000 items take 1 second. How long do 10 000 items take?
- [ ] About 10 seconds :: That is linear growth. Here each of 10 times as many items meets 10 times as many partners. | perf
- [x] About 100 seconds :: Yes, $10 \times 10$. We write $O(n^2)$. Attention compares every token with every other, which is why long texts are expensive.
- [ ] About 1000 seconds :: That is cubic growth, like multiplying two $n \times n$ matrices. | perf

--- number node="trade.py"
q: A tensor has shape $(32, 1024, 4096)$ in `float32`, which takes 4 bytes per number. How many MiB is that? (1 MiB = $2^{20}$ bytes)
answer: 512
unit: MiB
why: $2^5 \cdot 2^{10} \cdot 2^{12} = 2^{27}$ numbers, times $2^2$ bytes, is $2^{29}$ bytes $= 2^9$ MiB. Powers of two make this mental arithmetic. A network keeps many tensors of this size while it trains.

--- text
The third limit is waiting. Training is a small factory. One station prepares batches (read, decode, shuffle), the other computes. If they take turns, their times add up. If a helper prepares the next batch *while* the current one is computed, each step takes only as long as the slower station.

--- number node="split.py"
q: Preparing a batch takes 30 ms, computing takes 10 ms. How many helpers, working at the same time on different batches, do you need so that the computation never waits?
answer: 3
why: Together, three helpers deliver one batch every 10 ms. With one helper, a step takes 30 ms instead of 40. A fourth helper would only fill up memory.

--- code title="A helper that works ahead" node="split.py"
import time
from concurrent.futures import ThreadPoolExecutor

def load(i):  time.sleep(0.03); return i     # waiting for a disk
def train(b): time.sleep(0.01)               # computing

t = time.perf_counter()
for i in range(12):
    train(load(i))
print(f'taking turns:  {time.perf_counter() - t:.2f} s')

for helpers in (1, 3):
    t = time.perf_counter()
    with ThreadPoolExecutor(helpers) as pool:
        for batch in pool.map(load, range(12)):
            train(batch)
    print(f'{helpers} helper(s):   {time.perf_counter() - t:.2f} s')

--- predict node="split.py"
q: Those helpers were **threads**: they share one Python interpreter, and only one of them can execute Python code at any moment. When do threads *not* help?
- [ ] When loading waits for the disk or the network :: Waiting needs no interpreter. This is where threads shine, as you just saw. | concept
- [x] When loading is heavy Python work, like splitting text character by character :: Right. The threads queue up for the interpreter. Separate **processes** each have their own, which is what `num_workers` in PyTorch's loader starts.
- [ ] When there is more than one batch :: More batches is exactly when working ahead pays off. | concept

--- problem close-enough

--- problem bytes-and-flops

--- problem even-shards
