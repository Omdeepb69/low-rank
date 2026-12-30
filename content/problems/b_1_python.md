=== problem first-neuron
title: Your first function: one neuron
node: compose.py
stage: complete
load: 1/1
minutes: 4
tags: logic math

--- brief
Finish two small functions. Replace each `0` after `return` with the right calculation. Use the input names, not fixed numbers.

- `scale_and_shift(x, w, b)`: multiply `x` by the weight `w`, then add the bias `b`.
- `neuron(x1, x2, w1, w2, b)`: multiply each input by its own weight, add both products, then add `b`.

Then run the tests. A failed test tells you what it expected and what it got.

--- goals
- Write a function that returns a value
- Use inputs by name, so that one recipe serves all numbers

--- starter
def scale_and_shift(x, w, b):
    return 0

def neuron(x1, x2, w1, w2, b):
    return 0

--- solution
def scale_and_shift(x, w, b):
    return w * x + b

def neuron(x1, x2, w1, w2, b):
    return w1 * x1 + w2 * x2 + b

--- tests
def test_scale_and_shift():
    eq(scale_and_shift(3, 2, 1), 7, 'scale_and_shift(3, 2, 1)')

def test_neuron():
    eq(neuron(1, 2, 3, 4, 10), 21, 'neuron(1, 2, 3, 4, 10)')

def hidden_other_numbers():
    eq(scale_and_shift(-1, 5, 2), -3, 'scale_and_shift(-1, 5, 2)')
    eq(neuron(1, 1, 0, 0, 7), 7, 'weights of 0 should leave only the bias')

--- hints
- In Python, multiplication is `*` and must be written out. `2x` means nothing.
- `w * x + b` multiplies first and adds afterwards, just as in school.

--- why
$$y = w_1 x_1 + w_2 x_2 + b$$

The weights say how much each input matters, and in which direction. The bias shifts the result when all inputs are zero.

--- walkthrough
Each call fills the names with new values, works out the expression and hands it back. Nothing is remembered between calls.

--- mistakes
- [logic] Writing the numbers from the example into the function. It then works for one input only.
- [math] `w * (x + b)` also scales the bias.

--- further
- Call `neuron` inside `neuron`: use the output of one as an input of another. That is a two-layer network.

--- wrong logic
def scale_and_shift(x, w, b):
    return 7
def neuron(x1, x2, w1, w2, b):
    return 21

=== problem list-basics
title: Largest, average, split
node: compose.py
also: view.py
stage: component
load: 1/2
minutes: 8
tags: logic index

--- brief
Write three functions on lists of numbers. For the first two, use a `for` loop and not `max` or `sum`. You will never write them by hand again, but the pattern "carry a value through the loop" is everywhere.

- `average(xs)`: the sum divided by how many there are. `len(xs)` counts the items.
- `largest(xs)`: the biggest item. The list has at least one.
- `split_at(xs, n)`: two lists, the first `n` items and the rest. `return a, b` hands back two things.

A decision looks like this. The indented line runs only if the condition is true:

`if x > best:`
`    best = x`

--- goals
- Carry a running value through a loop
- Choose a safe starting value
- Split a list with two slices

--- starter
def average(xs):
    total = 0
    # loop over xs and add each item to total
    return total

def largest(xs):
    best = xs[0]
    return best

def split_at(xs, n):
    return xs, []

--- solution
def average(xs):
    total = 0
    for x in xs:
        total += x
    return total / len(xs)

def largest(xs):
    best = xs[0]
    for x in xs:
        if x > best:
            best = x
    return best

def split_at(xs, n):
    return xs[:n], xs[n:]

--- tests
def test_average():
    eq(average([2, 4, 9]), 5, 'average([2, 4, 9])')

def test_largest():
    eq(largest([3, 8, 1]), 8, 'largest([3, 8, 1])')

def test_split():
    eq(split_at([1, 2, 3, 4], 3), ([1, 2, 3], [4]), 'split_at([1, 2, 3, 4], 3)')

def hidden_all_negative():
    eq(largest([-5, -2, -9]), -2, 'largest([-5, -2, -9])')

def hidden_split_edges():
    eq(split_at([1, 2], 0), ([], [1, 2]), 'split_at([1, 2], 0)')
    eq(split_at([1, 2], 2), ([1, 2], []), 'split_at([1, 2], 2)')

--- hints
- `for x in xs:` followed by an indented `total += x` visits every item.
- `largest`: walk through all items and replace `best` whenever you meet something bigger.
- `split_at`: `xs[:n]` is everything before position `n`, and `xs[n:]` is everything from there on.

--- why
A loop with a carried value computes $s_t = g(s_{t-1}, x_t)$. For a sum, $g$ adds. For a maximum, $g$ keeps the larger. A recurrent neural network has exactly this form, with a learned $g$.

--- walkthrough
`average` divides once, after the loop. `largest` starts from a real item of the list, so it is right even if every number is negative.

--- mistakes
- [logic] Starting `largest` from `best = 0`. A list of negative numbers then returns 0, which is not even in the list.
- [index] Using `xs[n + 1:]` for the rest, which drops one item.

--- wrong logic
def average(xs):
    total = 0
    for x in xs:
        total += x
    return total / len(xs)
def largest(xs):
    best = 0
    for x in xs:
        if x > best:
            best = x
    return best
def split_at(xs, n):
    return xs[:n], xs[n:]

=== problem predict-slices
title: Read slices in your head
node: view.py
stage: predict
load: 1/1
minutes: 4
tags: index

--- brief
`x = [10, 11, 12, 13, 14, 15]`. Write down what each expression gives, **without running it**. Replace every `None` with a list or a number.

- `a`: `x[2:4]`
- `b`: `x[:3]`
- `c`: `x[-2:]`
- `d`: `x[::2]` (the third number is the step)
- `e`: `x[5]`
- `f`: `x[4:100]`

--- goals
- Read start, stop and step without running the code

--- starter
def predictions():
    return {'a': None, 'b': None, 'c': None, 'd': None, 'e': None, 'f': None}

--- solution
def predictions():
    return {'a': [12, 13], 'b': [10, 11, 12], 'c': [14, 15],
            'd': [10, 12, 14], 'e': 15, 'f': [14, 15]}

--- tests
X = [10, 11, 12, 13, 14, 15]

def test_start_and_stop():
    p = predictions()
    true(p['a'] == X[2:4], 'a: position 2 is the third item, and the stop is left out.', 'index')
    true(p['b'] == X[:3], 'b: no start means from the beginning. Three items.', 'index')

def test_negative_and_step():
    p = predictions()
    true(p['c'] == X[-2:], 'c: -2 is the second item from the end. No stop means to the end.', 'index')
    true(p['d'] == X[::2], 'd: every second item, beginning with the first.', 'index')

def hidden_single_and_beyond():
    p = predictions()
    true(p['e'] == X[5], 'e: a single position gives the item itself, not a list.', 'index')
    true(p['f'] == X[4:100], 'f: a slice that runs past the end is cut short. It is not an error.', 'index')

--- hints
- Number the items from 0: 10 is at 0, 15 is at 5.
- The length of `x[i:j]` is `j - i`, as long as both lie inside the list.

--- why
A slice with start $i$, stop $j$ and step $s$ takes positions $i,\ i+s,\ i+2s, \dots$ that are smaller than $j$. Leaving out the end makes neighbouring slices fit together: `x[:3]` and `x[3:]` share nothing and miss nothing.

--- walkthrough
`x[5]` drops the axis and gives a number. `x[5:6]` would keep it and give `[15]`. Asking for `x[100]` is an error, but the slice `x[4:100]` is not.

--- mistakes
- [index] Including the stop.
- [index] Counting from 1.

--- wrong index
def predictions():
    return {'a': [12, 13, 14], 'b': [10, 11, 12], 'c': [14, 15], 'd': [10, 12, 14], 'e': 15, 'f': [14, 15]}

=== problem build-vocab
title: Text to numbers and back
node: compose.py
stage: component
load: 2/2
minutes: 10
tags: logic index

--- brief
Networks read numbers, not letters. Write the smallest tokeniser there is.

A **dictionary** stores pairs: `d = {'a': 0}`. `d['b'] = 1` adds one, `d['b']` looks it up, and `for key, value in d.items():` walks through all pairs.

- `build_vocab(text)`: a dictionary from each different character to an id. Ids are 0, 1, 2 and so on, given in sorted order of the characters.
- `encode(text, vocab)`: the list of ids.
- `decode(ids, vocab)`: the text again.

`set(text)` keeps each character once, and `sorted(...)` puts them in order. `enumerate(xs)` yields pairs of position and item.

--- goals
- Store and look up pairs
- Invert a mapping
- Write two functions that undo each other

--- starter
def build_vocab(text):
    vocab = {}
    return vocab

def encode(text, vocab):
    return []

def decode(ids, vocab):
    return ''

--- solution
def build_vocab(text):
    return {ch: i for i, ch in enumerate(sorted(set(text)))}

def encode(text, vocab):
    return [vocab[ch] for ch in text]

def decode(ids, vocab):
    back = {i: ch for ch, i in vocab.items()}
    return ''.join(back[i] for i in ids)

--- tests
def test_vocab():
    eq(build_vocab('banana'), {'a': 0, 'b': 1, 'n': 2}, "build_vocab('banana')")

def test_encode():
    eq(encode('nab', {'a': 0, 'b': 1, 'n': 2}), [2, 0, 1], "encode('nab')")

def test_decode():
    eq(decode([2, 0, 1], {'a': 0, 'b': 1, 'n': 2}), 'nab', 'decode([2, 0, 1])')

def hidden_round_trip():
    text = 'To be, or not to be:\nthat is the question.'
    v = build_vocab(text)
    true(sorted(v.values()) == list(range(len(v))), 'The ids must be 0 to V-1 with no gap. Yours run from %d to %d for %d characters.' % (min(v.values()), max(v.values()), len(v)), 'index')
    eq(decode(encode(text, v), v), text, 'decode(encode(text))')

def hidden_unknown_character():
    raises(lambda: encode('z', {'a': 0}), KeyError, 'An unknown character should raise a KeyError, not vanish silently.')

--- hints
- `sorted(set('banana'))` is `['a', 'b', 'n']`. The id is the position in that list.
- To decode you need the reverse dictionary, from id to character.
- `''.join(['n', 'a', 'b'])` glues pieces into one text.

--- why
An id is only a name. That "n" is 2 and "a" is 0 does not make "n" larger in any useful sense. That is why the first layer of a language model looks the id up in a table of vectors instead of multiplying by it.

--- walkthrough
`{key: value for ... in ...}` builds a dictionary in one line, in the same way that `[...]` builds a list. Sorting makes the ids the same on every run. The order of a `set` of characters is not.

--- mistakes
- [logic] Giving ids in the order of a `set`. They change between runs, and a saved model becomes useless.
- [index] Starting at 1, which leaves a gap at 0 and one id too many for the table.

--- further
- Reserve id 0 for unknown characters and make `encode` use it.

--- wrong index
def build_vocab(text):
    return {ch: i + 1 for i, ch in enumerate(sorted(set(text)))}
def encode(text, vocab):
    return [vocab[ch] for ch in text]
def decode(ids, vocab):
    back = {i: ch for ch, i in vocab.items()}
    return ''.join(back[i] for i in ids)

=== problem layer-object
title: A layer is an object
node: compose.py
also: mix.py
stage: component
load: 2/2
minutes: 10
tags: logic api

--- brief
Write a class `Layer` in plain Python, with lists only.

- `Layer(weights, biases)`: `weights` is a list of rows, one row per output. `biases` has one number per output.
- Calling `layer(inputs)` returns a list: for each row, the weighted sum of the inputs plus that row's bias.
- `layer.count()` returns how many numbers the layer holds, weights and biases together.

Then write `run(layers, x)`: feed `x` through a list of layers, each one taking the previous output.

--- goals
- Keep data on `self` and use it in several methods
- Make an object callable
- Chain objects with a loop

--- starter
class Layer:
    def __init__(self, weights, biases):
        pass

    def __call__(self, inputs):
        pass

    def count(self):
        pass

def run(layers, x):
    pass

--- solution
class Layer:
    def __init__(self, weights, biases):
        self.weights = weights
        self.biases = biases

    def __call__(self, inputs):
        out = []
        for row, b in zip(self.weights, self.biases):
            total = b
            for w, x in zip(row, inputs):
                total += w * x
            out.append(total)
        return out

    def count(self):
        return sum(len(row) for row in self.weights) + len(self.biases)

def run(layers, x):
    for layer in layers:
        x = layer(x)
    return x

--- tests
def test_call():
    layer = Layer([[1, 2], [0, 1], [3, 0]], [0, 10, 0])
    eq(layer([5, 1]), [7, 11, 15], 'three outputs from two inputs')

def test_count():
    eq(Layer([[1, 2], [0, 1], [3, 0]], [0, 10, 0]).count(), 9, 'count()')

def hidden_two_layers():
    a = Layer([[1, 1], [1, -1]], [0, 0])
    b = Layer([[2, 0]], [1])
    eq(run([a, b], [3, 4]), [15], 'run([a, b], [3, 4])')

def hidden_called_twice():
    layer = Layer([[1, 1]], [5])
    layer([1, 1])
    eq(layer([1, 1]), [7], 'the second call must give the same answer as the first')

def hidden_objects_are_separate():
    a, b = Layer([[1]], [0]), Layer([[2]], [0])
    eq((a([1]), b([1])), ([1], [2]), 'two layers must not share weights')

--- hints
- In `__init__`, store both arguments: `self.weights = weights`.
- In `__call__`, loop over rows and biases together with `zip`. The inner loop is your neuron.
- `run` keeps overwriting one variable: `x = layer(x)`.

--- why
Row $i$ of the weights makes output $i$:

$$y_i = \sum_j W_{ij}\, x_j + b_i$$

Two inputs and three outputs need 3 rows of 2 weights and 3 biases. A real layer with 4096 inputs and outputs holds 16.8 million weights, in the same arrangement.

--- walkthrough
The object separates two moments. Creating the layer fixes its numbers. Calling it uses them. `run` is composition: $f_3(f_2(f_1(x)))$ written as a loop. PyTorch's `nn.Module` and `nn.Sequential` follow this design.

--- mistakes
- [api] Forgetting `self.` when reading: `weights` alone is not known inside `__call__`.
- [logic] Adding to `self.biases[i]` during the call. The layer then changes every time it is used.

--- wrong logic
class Layer:
    def __init__(self, weights, biases):
        self.weights, self.biases = weights, biases
    def __call__(self, inputs):
        for i, row in enumerate(self.weights):
            for w, x in zip(row, inputs):
                self.biases[i] += w * x
        return self.biases
    def count(self):
        return sum(len(r) for r in self.weights) + len(self.biases)
def run(layers, x):
    for layer in layers:
        x = layer(x)
    return x

=== problem shared-rows
title: Change one row, and they all change
node: view.py
also: compose.py
stage: debug
load: 2/1
minutes: 8
tags: view logic

--- brief
Three functions, each with the same hidden problem: two names for **one** list.

- `zeros(h, w)`: `h` rows of `w` zeros. Setting one cell must change one cell.
- `with_item(history, x)`: a new list that ends in `x`. The caller's list must stay as it was.
- `log_loss(value, log=None)`: append `value` to `log` and return it. Called without a log, it must start a fresh one every time.

Repair all three.

--- goals
- Know when Python copies (almost never) and when it shares
- Avoid lists as default arguments

--- starter
def zeros(h, w):
    return [[0] * w] * h

def with_item(history, x):
    new = history
    new.append(x)
    return new

def log_loss(value, log=[]):
    log.append(value)
    return log

--- solution
def zeros(h, w):
    return [[0] * w for _ in range(h)]

def with_item(history, x):
    return history + [x]

def log_loss(value, log=None):
    if log is None:
        log = []
    log.append(value)
    return log

--- tests
def test_zeros():
    g = zeros(3, 2)
    eq(g, [[0, 0], [0, 0], [0, 0]], 'zeros(3, 2)')
    g[0][0] = 5
    true(g[1][0] == 0, 'Setting row 0 also changed row 1. All rows are the same list.', 'view')

def test_history_untouched():
    old = [1, 2]
    eq(with_item(old, 3), [1, 2, 3], 'with_item([1, 2], 3)')
    true(old == [1, 2], "The caller's list was changed too.", 'view')

def hidden_fresh_log():
    log_loss(0.5)
    eq(log_loss(0.4), [0.4], 'a second call without a log')

def hidden_given_log_is_used():
    mine = [1]
    log_loss(2, mine)
    eq(mine, [1, 2], 'a log that is passed in should be appended to')

--- hints
- `[row] * 3` does not make three rows. It makes three references to one row.
- `new = history` gives the same list a second name. `history + [x]` builds a new list.
- A default value is created once, when the function is defined. Use `None` and build the list inside.

--- why
A variable holds a reference to an object. `=` copies the reference, never the contents. Numbers cannot be changed in place, so sharing them is harmless. Lists and tensors can.

--- walkthrough
`[0] * w` is safe, because the shared item is a number. `[... for _ in range(h)]` evaluates the inner expression once per row, so each row is a new list. Tensors behave like lists here: `b = a` shares, and `b = a.clone()` copies.

--- mistakes
- [view] Using `*` to repeat a list that holds lists.
- [logic] Returning a copy from `log_loss` even when a log was passed in.

--- further
- With a tensor `x`, try `row = x[0]; row += 1` and print `x`. Then try `row = row + 1`.

--- wrong view
def zeros(h, w):
    row = [0] * w
    return [row for _ in range(h)]
def with_item(history, x):
    return history + [x]
def log_loss(value, log=None):
    log = [] if log is None else log
    log.append(value)
    return log

=== problem crop-and-flip
title: Four image edits, one line each
node: view.py
stage: component
load: 1/2
minutes: 8
tags: index shape

--- brief
A grey image is an array of shape $(\ax{h}, \ax{w})$: rows from top to bottom, columns from left to right. Write each function as a single indexing expression. No loops.

- `crop(img, top, left, size)`: the square of side `size` whose upper left corner is at row `top` and column `left`.
- `half(img)`: every second row and every second column, starting at the first.
- `last_column(img)`: shape $(\ax{h})$.
- `mirror(img)`: left and right exchanged. PyTorch does not allow a step of -1, so use an index list or `.flip`.

--- goals
- Index two axes at once
- Know which axis is "left to right"

--- starter
import torch

def crop(img, top, left, size):
    raise NotImplementedError

def half(img):
    raise NotImplementedError

def last_column(img):
    raise NotImplementedError

def mirror(img):
    raise NotImplementedError

--- solution
import torch

def crop(img, top, left, size):
    return img[top:top + size, left:left + size]

def half(img):
    return img[::2, ::2]

def last_column(img):
    return img[:, -1]

def mirror(img):
    return img.flip(1)

--- tests
def test_crop():
    img = torch.arange(30.).view(5, 6)
    got = crop(img, 1, 2, 3)
    true(not torch.equal(got, img[2:5, 1:4]), 'top and left are swapped. Rows come first, columns second.', 'index')
    close(got, torch.tensor([[8., 9., 10.], [14., 15., 16.], [20., 21., 22.]]), msg='crop(img, 1, 2, 3)')

def test_half():
    img = torch.arange(20.).view(4, 5)
    close(half(img), torch.tensor([[0., 2., 4.], [10., 12., 14.]]), msg='half')

def test_last_column():
    img = torch.arange(6.).view(2, 3)
    close(last_column(img), torch.tensor([2., 5.]), msg='last_column')

def hidden_mirror():
    img = torch.arange(6.).view(2, 3)
    close(mirror(img), torch.tensor([[2., 1., 0.], [5., 4., 3.]]), msg='mirror')

def hidden_input_unchanged():
    img = torch.arange(6.).view(2, 3)
    mirror(img), half(img), crop(img, 0, 0, 2)
    close(img, torch.arange(6.).view(2, 3), msg='the original image')

--- hints
- The first index picks rows, the second picks columns: `img[rows, columns]`.
- A crop that starts at `top` stops at `top + size`.
- `img.flip(1)` reverses axis 1, the columns.

--- why
These are data augmentations. A mirrored or shifted cat is still a cat, so each edit creates a new training image for free. They cost almost nothing: the first three do not even copy the pixels.

--- walkthrough
`img[:, -1]` uses a number for the second axis, so that axis disappears and the result has shape $(h)$. `img[:, -1:]` would keep it as $(h, 1)$. `flip` copies, because PyTorch cannot describe memory that is read backwards.

--- mistakes
- [index] Swapping `top` and `left`. The crop is right only on the diagonal.
- [index] `flip(0)` turns the picture upside down instead of mirroring it.

--- wrong index
import torch
def crop(img, top, left, size): return img[left:left + size, top:top + size]
def half(img): return img[::2, ::2]
def last_column(img): return img[:, -1]
def mirror(img): return img.flip(1)

=== problem next-token-windows
title: Every window of a text at once
node: view.py
also: mix.py shape.py
stage: scratch
load: 2/2
minutes: 12
tags: index shape perf

--- brief
A language model learns to predict the next token. Its training data is made of windows cut from one long row of ids.

`windows(ids, T)` takes `ids` with shape $(N)$ and returns `(x, y)`, both of shape $(N - \ax{T},\ \ax{T})$:

- row `i` of `x` is `ids[i], ids[i+1], ...`, `T` ids long
- `y` is the same window moved on by one, so `y[i, t]` is the token that follows `x[i, t]`

For `ids = [5, 6, 7, 8]` and `T = 2`: `x = [[5, 6], [6, 7]]` and `y = [[6, 7], [7, 8]]`.

Do not use a Python loop.

--- goals
- Index with a whole array of positions
- Build a table of positions by broadcasting
- Avoid the off-by-one error at the end

--- starter
import torch

def windows(ids, T):
    raise NotImplementedError

--- solution
import torch

def windows(ids, T):
    starts = torch.arange(len(ids) - T)               # (N-T,)
    pos = starts[:, None] + torch.arange(T)           # (N-T, T)
    return ids[pos], ids[pos + 1]

--- tests
def test_small():
    x, y = windows(torch.tensor([5, 6, 7, 8]), 2)
    close(x, torch.tensor([[5, 6], [6, 7]]), msg='x')
    close(y, torch.tensor([[6, 7], [7, 8]]), msg='y')

def test_shape():
    x, y = windows(torch.arange(100), 8)
    shape(x, (92, 8), 'x')
    shape(y, (92, 8), 'y')

def hidden_y_follows_x():
    ids = torch.randint(50, (40,))
    x, y = windows(ids, 5)
    true(not torch.equal(x, y), 'y is the same as x. It should be one step further.', 'index')
    close(y[:, :-1], x[:, 1:], msg='y without its last column should be x without its first')
    close(y[:, -1], ids[5:], msg='the last column of y')

def hidden_no_loop():
    ids = torch.arange(400)
    n = ops(lambda: windows(ids, 8))
    true(n < 60, 'This uses %d tensor operations for 392 windows. Build all positions at once.' % n, 'perf')

--- hints
- First build a table `pos` of shape $(N - T, T)$ that says *which position* goes into each cell.
- Row `i` of the table is `i + 0, i + 1, ..., i + T - 1`: a column of starts plus a row of offsets.
- `ids[pos]` looks up every entry of the table and has the shape of the table. For `y`, use `pos + 1`.

--- why
The last window must leave room for one more token, its final target. So the largest start is $N - T - 1$, which gives $N - T$ windows.

One window of length $T$ holds $T$ training examples: predict token 1 from token 0, token 2 from tokens 0 and 1, and so on. A transformer solves all of them in one pass.

--- walkthrough
`starts[:, None]` has shape $(N-T, 1)$ and `arange(T)` has shape $(T)$. Broadcasting adds every start to every offset. Indexing with an integer array returns an array of the same shape, filled by lookup.

--- mistakes
- [index] Using `N - T + 1` windows. The last target would lie beyond the end.
- [index] Returning `y = x`. The loss then falls to almost zero, because the model only has to copy.
- [perf] Stacking slices in a loop. It is correct, and slow for a long text.

--- faster
`w = ids.unfold(0, T + 1, 1)` gives all windows of length $T + 1$ as a view, without copying. Then `x, y = w[:, :-1], w[:, 1:]`.

--- wrong index
import torch
def windows(ids, T):
    pos = torch.arange(len(ids) - T)[:, None] + torch.arange(T)
    return ids[pos], ids[pos]

--- wrong perf
import torch
def windows(ids, T):
    n = len(ids) - T
    return torch.stack([ids[i:i + T] for i in range(n)]), torch.stack([ids[i + 1:i + T + 1] for i in range(n)])

=== problem pick-per-row
title: One entry from every row
node: view.py
also: mix.py
stage: component
load: 2/1
minutes: 8
tags: index shape

--- brief
`P` has shape $(\ax{B}, \ax{V})$: for each example, a probability for each class. `y` has shape $(\ax{B})$ and holds the id of the true class.

- `true_prob(P, y)`: the probability that each example gave to its own true class, shape $(\ax{B})$.
- `is_correct(P, y)`: shape $(\ax{B})$, True where the class with the highest probability is the true one.
- `without_true(P, y)`: a copy of `P` in which the entry of the true class is 0. `P` itself must not change.

No loops.

--- goals
- Pair two index arrays position by position
- Tell `P[:, y]` from `P[rows, y]`

--- starter
import torch

def true_prob(P, y):
    raise NotImplementedError

def is_correct(P, y):
    raise NotImplementedError

def without_true(P, y):
    raise NotImplementedError

--- solution
import torch

def true_prob(P, y):
    return P[torch.arange(len(y)), y]

def is_correct(P, y):
    return P.argmax(dim=1) == y

def without_true(P, y):
    out = P.clone()
    out[torch.arange(len(y)), y] = 0
    return out

--- tests
def test_true_prob():
    P = torch.tensor([[.7, .2, .1], [.1, .3, .6]])
    close(true_prob(P, torch.tensor([0, 1])), torch.tensor([.7, .3]), msg='true_prob')

def test_is_correct():
    P = torch.tensor([[.7, .2, .1], [.1, .3, .6]])
    eq(is_correct(P, torch.tensor([0, 1])).tolist(), [True, False], 'is_correct')

def hidden_random():
    P, y = torch.rand(6, 6).softmax(1), torch.randint(6, (6,))
    close(true_prob(P, y), torch.stack([P[i, y[i]] for i in range(6)]), msg='true_prob on a square table')

def hidden_copy():
    P = torch.rand(4, 3)
    before = P.clone()
    out = without_true(P, torch.tensor([0, 2, 1, 1]))
    true(torch.equal(P, before), 'Your function changed P itself. Work on a copy.', 'view')
    eq(int((out == 0).sum()), 4, 'number of zeros')
    close(out, ref.without_true(P, torch.tensor([0, 2, 1, 1])), msg='without_true')

--- hints
- Example 0 needs entry `P[0, y[0]]`, example 1 needs `P[1, y[1]]`. Write down the list of row numbers.
- `P[rows, cols]` with two arrays of the same length walks through both together and picks one entry per pair.

--- why
The loss of a classifier is $-\log P_{b,\,y_b}$ averaged over the batch. The inner part is exactly this lookup. You will write it again when you build cross-entropy.

--- walkthrough
`P[:, y]` means "all rows, and for each the columns in `y`", so it has shape $(B, B)$. Your answer is only its diagonal. `P[torch.arange(B), y]` pairs the two arrays instead. `P.gather(1, y[:, None])[:, 0]` does the same.

--- mistakes
- [shape] `P[:, y]` returns every row at every listed column.
- [view] Writing the zeros into `P`. Its owner may still need it.

--- wrong shape
import torch
def true_prob(P, y): return P[:, y]
def is_correct(P, y): return P.argmax(1) == y
def without_true(P, y):
    out = P.clone(); out[torch.arange(len(y)), y] = 0
    return out

=== problem shape-of-nested
title: Find the shape of a list of lists
node: shape.py
also: compose.py
stage: scratch
load: 2/2
minutes: 10
tags: shape logic

--- brief
Write `shape_of(x)` in plain Python. It returns the shape that `torch.tensor(x)` would have, as a tuple.

- a plain number has shape `()`
- `[1, 2, 3]` has shape `(3,)`
- `[[1, 2, 3], [4, 5, 6]]` has shape `(2, 3)`, and so on to any depth
- a ragged list, such as `[[1, 2], [3]]`, has no shape: `raise ValueError('ragged')`
- the empty list has shape `(0,)`

`isinstance(x, list)` tells you whether `x` is a list. Tuples are glued with `+`: `(2,) + (3, 4)` is `(2, 3, 4)`.

A function may call itself. That is often the shortest way to handle nested data.

--- goals
- See a shape as one length per level of nesting
- Write a small recursive function
- Refuse input that has no valid answer

--- starter
def shape_of(x):
    raise NotImplementedError

--- solution
def shape_of(x):
    if not isinstance(x, list):
        return ()
    if len(x) == 0:
        return (0,)
    inner = [shape_of(item) for item in x]
    if any(s != inner[0] for s in inner):
        raise ValueError('ragged')
    return (len(x),) + inner[0]

--- tests
def test_flat():
    eq(shape_of(7), (), 'a number')
    eq(shape_of([1, 2, 3]), (3,), '[1, 2, 3]')

def test_nested():
    eq(shape_of([[1, 2, 3], [4, 5, 6]]), (2, 3), 'two rows of three')
    eq(shape_of([[[1], [2]], [[3], [4]], [[5], [6]]]), (3, 2, 1), 'three levels')

def test_ragged():
    raises(lambda: shape_of([[1, 2], [3]]), ValueError, '[[1, 2], [3]] should raise a ValueError')

def hidden_deep_ragged():
    raises(lambda: shape_of([[[1], [2]], [[3], [4, 5]]]), ValueError, 'The mismatch sits one level down, in the last block.')
    raises(lambda: shape_of([1, [2]]), ValueError, 'A number next to a list is ragged as well.')

def hidden_empty():
    eq(shape_of([]), (0,), 'the empty list')

--- hints
- The first entry of the shape is `len(x)`. The other entries are the shape of any one item.
- When does it end? At a number, which has the shape `()`.
- Collect the shapes of *all* items. If they are not all equal, the list is ragged.

--- why
An array stores no nesting, only a flat run of numbers and its shape. That works only if every row has the same length. This is why sentences of different length must be padded before they fit into one tensor.

--- walkthrough
Each call removes one level of nesting and trusts the inner call with the rest. The check compares complete inner shapes, so a difference at any depth is found.

--- mistakes
- [logic] Looking only at `x[0]`. Ragged lists then receive a confident, wrong shape.
- [logic] Comparing only the lengths of the items. `[[[1], [2]], [[3], [4, 5]]]` has two items of length 2.

--- wrong logic
def shape_of(x):
    if not isinstance(x, list):
        return ()
    if not x:
        return (0,)
    return (len(x),) + shape_of(x[0])

=== problem broadcast-by-hand
title: Will these two shapes fit?
node: shape.py
also: mix.py
stage: scratch
load: 3/2
minutes: 12
tags: shape logic

--- brief
Write `broadcast_shape(a, b)` in plain Python. `a` and `b` are tuples of whole numbers. Return the shape of `x + y` for arrays with these shapes, or `raise ValueError` if they do not fit.

The rule once more:

- line the shapes up from the right, and treat a missing axis as 1
- two lengths fit if they are equal or if one of them is 1
- a length of 1 takes on the other length, whatever that is

Do not use torch.

--- goals
- Turn a rule into code that covers every case
- Predict broadcasting without running it

--- starter
def broadcast_shape(a, b):
    raise NotImplementedError

--- solution
def broadcast_shape(a, b):
    n = max(len(a), len(b))
    a = (1,) * (n - len(a)) + tuple(a)
    b = (1,) * (n - len(b)) + tuple(b)
    out = []
    for p, q in zip(a, b):
        if p != q and p != 1 and q != 1:
            raise ValueError('axes of length %d and %d do not fit' % (p, q))
        out.append(q if p == 1 else p)
    return tuple(out)

--- tests
def test_same_length():
    eq(broadcast_shape((2, 3), (2, 1)), (2, 3), '(2, 3) with (2, 1)')
    eq(broadcast_shape((4, 1), (1, 5)), (4, 5), '(4, 1) with (1, 5)')

def test_missing_axes():
    eq(broadcast_shape((8, 4, 3), (3,)), (8, 4, 3), '(8, 4, 3) with (3,)')
    eq(broadcast_shape((3,), (3, 1)), (3, 3), '(3,) with (3, 1)')

def test_does_not_fit():
    raises(lambda: broadcast_shape((2, 3), (2,)), ValueError, '(2, 3) with (2,) should raise: 3 meets 2.')

def hidden_scalars():
    eq(broadcast_shape((), (5, 2)), (5, 2), 'a single number with (5, 2)')
    eq(broadcast_shape((), ()), (), 'two single numbers')

def hidden_empty_axis():
    eq(broadcast_shape((0, 3), (1, 3)), (0, 3), 'a length of 1 next to a length of 0')

--- hints
- Make both tuples equally long first, by putting ones in **front** of the shorter one.
- `(1,) * 2` is `(1, 1)`. Then `zip` walks through both shapes together.
- For a pair `p, q`: if `p == 1` the answer is `q`, otherwise the pair must agree or `q` must be 1, and the answer is `p`.

--- why
Formally, output index $(i, j)$ reads the input at index 0 along every axis of length 1. The value is reused, not copied, so a stretched axis costs no memory.

--- walkthrough
Padding in front is what "line up from the right" means. The condition is checked per axis, and one bad axis rejects the whole pair.

--- mistakes
- [shape] Padding at the end. Then $(2, 3)$ would accept $(2)$, which PyTorch refuses.
- [logic] Returning `max(p, q)`. It works until an axis is empty: 1 stretched to 0 is 0.

--- wrong logic
def broadcast_shape(a, b):
    n = max(len(a), len(b))
    a = (1,) * (n - len(a)) + tuple(a)
    b = (1,) * (n - len(b)) + tuple(b)
    out = []
    for p, q in zip(a, b):
        if p != q and 1 not in (p, q):
            raise ValueError
        out.append(max(p, q))
    return tuple(out)

=== problem transpose-not-reshape
title: The scrambled photograph
node: shape.math
also: shape.py view.py
stage: debug
load: 2/1
minutes: 8
tags: shape view

--- brief
A photo arrives with its colour channels last, as $(\ax{h}, \ax{w}, \ax{C})$. PyTorch wants channels first. Both functions return the right **shape**, and the network still learns nothing, because the pixels are scrambled.

- `channels_first(img)`: $(\ax{h}, \ax{w}, \ax{C}) \to (\ax{C}, \ax{h}, \ax{w})$
- `to_pixel_rows(x)`: $(\ax{B}, \ax{C}, \ax{h}, \ax{w}) \to (\ax{B}, \ax{h}\ax{w}, \ax{C})$, one row per pixel holding its channel values, pixels read row by row

Repair both.

--- goals
- Separate two questions: which axis comes first, and how axes are grouped
- Check values, not only shapes

--- starter
import torch

def channels_first(img):
    h, w, C = img.shape
    return img.reshape(C, h, w)

def to_pixel_rows(x):
    B, C, h, w = x.shape
    return x.reshape(B, h * w, C)

--- solution
import torch

def channels_first(img):
    return img.permute(2, 0, 1)

def to_pixel_rows(x):
    return x.flatten(2).transpose(1, 2)      # (B, C, h*w) -> (B, h*w, C)

--- tests
def test_one_colour():
    img = torch.zeros(2, 3, 3)
    img[..., 0] = 1                       # a purely red picture
    out = channels_first(img)
    shape(out, (3, 2, 3), 'channels_first')
    close(out[0], torch.ones(2, 3), msg='the red channel of a red picture')

def test_pixel_rows():
    x = torch.arange(12.).view(1, 3, 2, 2)
    out = to_pixel_rows(x)
    shape(out, (1, 4, 3), 'to_pixel_rows')
    close(out[0, 0], x[0, :, 0, 0], msg='the first row should hold the 3 channels of the top left pixel')

def hidden_random_image():
    img = torch.randn(4, 5, 3)
    close(channels_first(img), ref.channels_first(img), msg='channels_first')

def hidden_random_batch():
    x = torch.randn(2, 3, 4, 5)
    close(to_pixel_rows(x), ref.to_pixel_rows(x), msg='to_pixel_rows')

--- hints
- `reshape` never moves a number. It reads the memory in the same order and cuts it at other places.
- To change which axis comes first, use `permute` or `transpose`.
- `to_pixel_rows`: first merge the last two axes, which are neighbours in the right order. Then swap the result with the channel axis.

--- why
An array is a flat run of numbers. For shape $(h, w, C)$, entry $(i, j, c)$ sits at position $(i\,w + j)\,C + c$. Reshape keeps positions and changes the formula. Permute changes which axis each index belongs to.

Merging is safe only for axes that are neighbours and already in the right order.

--- walkthrough
`permute(2, 0, 1)` reads as: the new axis 0 is the old axis 2, and so on. `flatten(2)` merges $h$ and $w$ into one axis with columns moving fastest, which is reading row by row.

--- mistakes
- [shape] Trusting the shape. Every reshape with the right sizes passes a shape check.
- [index] `permute(1, 2, 0)` is the opposite direction, from channels first to channels last.

--- wrong shape
import torch
def channels_first(img): return img.transpose(0, 2)
def to_pixel_rows(x): return x.flatten(2).transpose(1, 2)

=== problem standardize-columns
title: Put every feature on the same scale
node: mix.py
also: shape.py
stage: component
load: 2/1
minutes: 8
tags: shape numerics

--- brief
`X` has shape $(N, \ax{C})$: $N$ people, and for each the height in metres, the income and so on. The columns live on wildly different scales. Fix that without a loop.

`standardize(X, eps=1e-6)` returns `(Z, mean, std)`:

- `mean` and `std` have shape $(1, \ax{C})$, one number per column
- `Z = (X - mean) / std`, so that each column of `Z` has mean 0 and standard deviation 1
- use `unbiased=False` in the standard deviation (divide by $N$)
- a column where everyone has the same value must become 0, not `nan`: never divide by less than `eps`

--- goals
- Reduce along the right axis and keep it for broadcasting
- Guard a division

--- starter
import torch

def standardize(X, eps=1e-6):
    raise NotImplementedError

--- solution
import torch

def standardize(X, eps=1e-6):
    mean = X.mean(dim=0, keepdim=True)                       # (1, C)
    std = X.std(dim=0, unbiased=False, keepdim=True)         # (1, C)
    return (X - mean) / std.clamp_min(eps), mean, std

--- tests
def test_shapes():
    Z, m, s = standardize(torch.randn(10, 4))
    shape(Z, (10, 4), 'Z')
    shape(m, (1, 4), 'mean')
    shape(s, (1, 4), 'std')

def test_columns_are_standard():
    X = torch.randn(50, 3) * torch.tensor([1., 100., .01]) + torch.tensor([5., -300., 0.])
    Z = standardize(X)[0]
    close(Z.mean(0), torch.zeros(3), tol=1e-3, msg='column means')
    close(Z.std(0, unbiased=False), torch.ones(3), tol=1e-3, msg='column standard deviations')

def hidden_square_input():
    X = torch.randn(5, 5) * torch.arange(1., 6.)
    close(standardize(X)[0], ref.standardize(X)[0], msg='a square X hides mistakes with the axis')

def hidden_constant_column():
    X = torch.randn(8, 2)
    X[:, 1] = 7.
    close(standardize(X)[0][:, 1], torch.zeros(8), msg='the constant column')

--- hints
- You want one mean per column. So the axis that must disappear is the one that counts people.
- `keepdim=True` leaves shape $(1, C)$, which broadcasts over all rows.
- `std.clamp_min(eps)` replaces everything below `eps` by `eps`.

--- why
$$Z_{nc} = \frac{X_{nc} - \mu_c}{\sigma_c}$$

If income is a million times larger than height, a weight on income has a million times more effect, and no single step size suits both. After standardising, one step size works for all columns.

--- walkthrough
The function returns `mean` and `std` because new data must be treated with the **training** numbers. Batch normalisation is this function applied inside a network, with a learned scale and shift behind it.

--- mistakes
- [shape] `dim=1` averages height and income of one person, which means nothing.
- [numerics] Dividing by a standard deviation of 0 gives `nan`, which then spreads through every later layer.

--- wrong shape
import torch
def standardize(X, eps=1e-6):
    mean = X.mean(dim=1, keepdim=True)
    std = X.std(dim=1, unbiased=False, keepdim=True)
    return (X - mean) / std.clamp_min(eps), mean, std

--- wrong numerics
import torch
def standardize(X, eps=1e-6):
    mean = X.mean(0, keepdim=True)
    std = X.std(0, unbiased=False, keepdim=True)
    return (X - mean) / std, mean, std

=== problem kill-the-loop
title: Three slow functions
node: mix.py
stage: optimize
load: 2/1
minutes: 10
tags: perf shape

--- brief
These functions are correct, and slow. Rewrite each one without a Python loop. The results must stay the same.

- `relu(x)`: negative values become 0. `x` has shape $(N)$.
- `spread(X)`: for each row, the largest minus the smallest value, shape $(N)$.
- `share_above(X, limit)`: for each column, the fraction of rows above `limit`, shape $(\ax{C})$.

The tests count tensor operations. A loop needs hundreds, an array expression a handful.

--- goals
- Replace `if` by a comparison or a clamp
- Name the axis to reduce instead of looping over the other one

--- starter
import torch

def relu(x):
    out = torch.zeros(len(x))
    for i in range(len(x)):
        if x[i] > 0:
            out[i] = x[i]
    return out

def spread(X):
    out = torch.zeros(X.shape[0])
    for i in range(X.shape[0]):
        out[i] = X[i].max() - X[i].min()
    return out

def share_above(X, limit):
    N, C = X.shape
    out = torch.zeros(C)
    for c in range(C):
        hits = 0
        for n in range(N):
            if X[n, c] > limit:
                hits += 1
        out[c] = hits / N
    return out

--- solution
import torch

def relu(x):
    return x.clamp_min(0)

def spread(X):
    return X.max(dim=1).values - X.min(dim=1).values

def share_above(X, limit):
    return (X > limit).float().mean(dim=0)

--- tests
def test_values():
    x = torch.tensor([-1., 2., 0., 3.])
    close(relu(x), torch.tensor([0., 2., 0., 3.]), msg='relu')
    X = torch.tensor([[1., 5., 2.], [0., 0., 4.]])
    close(spread(X), torch.tensor([4., 4.]), msg='spread')
    close(share_above(X, 1.5), torch.tensor([0., .5, 1.]), msg='share_above')

def test_few_operations():
    x, X = torch.randn(100), torch.randn(100, 4)
    for name, f in [('relu', lambda: relu(x)), ('spread', lambda: spread(X)), ('share_above', lambda: share_above(X, 0.))]:
        n = ops(f)
        true(n < 30, '%s uses %d tensor operations. There is still a loop in it.' % (name, n), 'perf')

def hidden_random():
    x, X = torch.randn(50), torch.randn(7, 9)
    close(relu(x), ref.relu(x), msg='relu')
    close(spread(X), ref.spread(X), msg='spread')
    close(share_above(X, .3), ref.share_above(X, .3), msg='share_above')

--- hints
- `x.clamp_min(0)` lifts everything below 0 up to 0.
- `X.max(dim=1)` returns two things: `.values` and `.indices`.
- A fraction is the mean of a yes/no question. Turn True and False into 1 and 0 with `.float()`.

--- why
A loop over $N$ elements pays Python's overhead $N$ times, roughly a microsecond or more per tensor operation. The arithmetic itself takes about a nanosecond. An array operation pays the overhead once.

--- walkthrough
`(X > limit).float().mean(0)` is worth remembering. Accuracy is the same line: `(pred == y).float().mean()`.

--- mistakes
- [perf] Moving the loop into a list comprehension. It is still a loop.
- [shape] Reducing over `dim=0` in `spread` gives one value per column.

--- wrong perf
import torch
def relu(x): return x.clamp_min(0)
def spread(X): return torch.stack([r.max() - r.min() for r in X])
def share_above(X, limit): return (X > limit).float().mean(0)

=== problem pairwise-distances
title: Every distance to every point
node: mix.py
also: mix.math trade.py
stage: optimize
load: 3/2
minutes: 15
tags: shape numerics perf

--- brief
`X` is $(N, \ax{C})$ and `Y` is $(M, \ax{C})$. Return the $(N, M)$ matrix of **squared** distances between each row of `X` and each row of `Y`.

The starter is correct. It has two problems. It loops, and the obvious repair `(X[:, None] - Y[None]) ** 2` builds an $(N, M, \ax{C})$ block: 40 GB for ten thousand points with 100 features.

Write `sq_dists(X, Y)` so that

- there is no Python loop
- no intermediate array has more than two axes longer than 1
- no result is below 0, because someone will take a square root

Do not call `torch.cdist`.

--- goals
- Expand a square to avoid a large intermediate array
- Combine two reductions and one matrix product by broadcasting
- Notice where rounding breaks a mathematical fact

--- starter
import torch

def sq_dists(X, Y):
    out = torch.zeros(len(X), len(Y))
    for i in range(len(X)):
        for j in range(len(Y)):
            out[i, j] = ((X[i] - Y[j]) ** 2).sum()
    return out

--- solution
import torch

def sq_dists(X, Y):
    xx = (X * X).sum(1, keepdim=True)        # (N, 1)
    yy = (Y * Y).sum(1)                      # (M,) broadcasts as (1, M)
    return (xx + yy - 2 * X @ Y.T).clamp_min(0)

--- tests
def test_small():
    X = torch.tensor([[0., 0.], [3., 4.]])
    Y = torch.tensor([[0., 0.], [3., 0.], [0., 1.]])
    close(sq_dists(X, Y), torch.tensor([[0., 9., 1.], [25., 16., 18.]]), msg='squared distances')

def test_no_loop():
    X, Y = torch.randn(30, 4), torch.randn(20, 4)
    n = ops(lambda: sq_dists(X, Y))
    true(n < 60, 'This uses %d tensor operations for 600 pairs. Compute all pairs at once.' % n, 'perf')

def hidden_random():
    X, Y = torch.randn(9, 5), torch.randn(6, 5)
    close(sq_dists(X, Y), ref.sq_dists(X, Y), msg='random points')

def hidden_no_big_block():
    X, Y = torch.randn(11, 5), torch.randn(7, 5)
    with torch.autograd.profiler.profile(record_shapes=True) as p:
        sq_dists(X, Y)
    big = [s for e in p.function_events for s in e.input_shapes if sum(d > 1 for d in s) > 2]
    true(not big, 'An intermediate array of shape %s appears. Expand the square instead.' % (tuple(big[0]) if big else (),), 'perf')

def hidden_never_negative():
    X = torch.randn(200, 64) * 100
    d = sq_dists(X, X)
    true((d >= 0).all(), 'Rounding produced a negative squared distance (%.3g). Its square root would be nan.' % d.min().item(), 'numerics')

--- hints
- Expand $\lVert x - y\rVert^2$ as you would expand $(a - b)^2$. Which term needs both points?
- The cross term $x \cdot y$ for all pairs is one matrix product, `X @ Y.T`.
- Row lengths of `X` with shape $(N, 1)$ plus those of `Y` with shape $(M)$ broadcast to $(N, M)$. Finish with `clamp_min(0)`.

--- why
$$\lVert x - y\rVert^2 = \lVert x\rVert^2 + \lVert y\rVert^2 - 2\,x\cdot y$$

The first two terms need one number per point. Only the last needs both, and a matrix product computes it without ever storing the $C$ products per pair.

The price: for two nearly equal points, large numbers cancel and leave rounding noise, which may be slightly negative.

--- walkthrough
Work is still $N M C$ multiplications. What changed is memory, from $NMC$ to $NM$, and the overhead of the loop. The same trick runs in nearest-neighbour search, k-means, kernels and vector quantisation.

--- mistakes
- [perf] `X[:, None] - Y[None]` is short and right, and runs out of memory first.
- [numerics] Taking the square root without the clamp.
- [shape] Adding `xx` with shape $(N)$ to `yy` with shape $(M)$. It fails, or for $N = M$ gives a silent error.

--- faster
Process `X` in blocks of rows if even $(N, M)$ is too large, and keep only the nearest few of each block.

--- wrong perf
import torch
def sq_dists(X, Y):
    return ((X[:, None] - Y[None]) ** 2).sum(-1)

--- wrong numerics
import torch
def sq_dists(X, Y):
    return (X * X).sum(1, keepdim=True) + (Y * Y).sum(1) - 2 * X @ Y.T

=== problem seeded-split
title: A split you can repeat
node: sample.py
also: view.py
stage: component
load: 2/2
minutes: 10
tags: logic leak

--- brief
Write `split_indices(n, val_fraction, seed)`. It divides the numbers `0` to `n - 1` at random into two tensors `(train, val)`.

- `val` holds `int(n * val_fraction)` of them, `train` holds the rest
- every number appears exactly once
- the same seed gives the same split, another seed gives another one
- the function must not touch the **global** random state. Calling it must not change anybody else's random numbers.

--- goals
- Use a private generator
- Split a permutation, so that no overlap is possible

--- starter
import torch

def split_indices(n, val_fraction, seed):
    raise NotImplementedError

--- solution
import torch

def split_indices(n, val_fraction, seed):
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(n, generator=g)
    k = int(n * val_fraction)
    return order[k:], order[:k]

--- tests
def test_sizes():
    tr, va = split_indices(10, 0.2, seed=0)
    eq((len(tr), len(va)), (8, 2), 'sizes of train and val')

def test_every_index_once():
    tr, va = split_indices(101, 0.3, seed=1)
    both = torch.cat([tr, va]).sort().values
    true(torch.equal(both, torch.arange(101)), 'Some index is missing or appears twice. An index in both parts leaks validation data into training.', 'leak')

def test_repeatable():
    a, b = split_indices(50, 0.2, seed=3), split_indices(50, 0.2, seed=3)
    true(torch.equal(a[1], b[1]), 'The same seed gave two different splits.')
    true(not torch.equal(a[1], split_indices(50, 0.2, seed=4)[1]), 'Two seeds gave the same split.')

def hidden_is_shuffled():
    tr, va = split_indices(1000, 0.1, seed=0)
    true(300 < va.float().mean() < 700, 'The validation part comes from one end of the data. If the data is sorted by class, that is a disaster.')

def hidden_global_state():
    torch.manual_seed(0)
    want = torch.rand(3)
    torch.manual_seed(0)
    split_indices(20, 0.5, seed=9)
    true(torch.equal(torch.rand(3), want), 'Your function moved the global random state. Pass generator=g instead of calling torch.manual_seed.')

--- hints
- `torch.randperm(n)` is a shuffled list of 0 to n-1. Two slices of it can never overlap.
- `g = torch.Generator().manual_seed(seed)` creates private dice. Pass `generator=g` to `randperm`.

--- why
Two separate random draws would overlap: if you pick 20% twice, about 4% of the data lands in both. Cutting **one** permutation in two makes overlap impossible by construction, so there is nothing left to check.

--- walkthrough
The order of the two slices does not matter, as long as they use the same `k`. Keep the seed of the split apart from the seed of the training. Otherwise, repeating an experiment with five seeds also gives you five different validation sets.

--- mistakes
- [leak] Drawing `val` with `randint`, which can repeat an index and leaves it in `train` too.
- [logic] Calling `torch.manual_seed(seed)` inside a helper. It resets everybody's dice.

--- further
- Make the split stable when data is added: decide by a hash of each example's id instead of by its position.

--- wrong logic
import torch
def split_indices(n, val_fraction, seed):
    torch.manual_seed(seed)
    order = torch.randperm(n)
    k = int(n * val_fraction)
    return order[k:], order[:k]

--- wrong leak
import torch
def split_indices(n, val_fraction, seed):
    g = torch.Generator().manual_seed(seed)
    k = int(n * val_fraction)
    return torch.randperm(n, generator=g)[k:], torch.randperm(n, generator=g)[:k]

=== problem weighted-dice
title: Draw from any distribution with a ruler
node: sample.py
also: sample.math mix.py
stage: scratch
load: 3/2
minutes: 14
tags: index numerics perf

--- brief
Your generator only gives numbers spread evenly over $[0, 1)$. Turn them into draws from any distribution.

`draw(p, u)` takes

- `p`, shape $(\ax{V})$: weights that are not negative. They need not sum to 1.
- `u`, shape $(N)$: even random numbers, $0 \le u < 1$

and returns $(N)$ class ids. Picture a ruler of length 1, cut into $\ax{V}$ pieces with lengths proportional to `p`. Each `u` points at a place on the ruler. Return the number of the piece.

A piece that begins exactly at `u` owns that point. A class with weight 0 must never be drawn. No Python loop.

`torch.cumsum` and `torch.searchsorted` will help.

--- goals
- Sample by inverting a cumulative sum
- Handle boundaries and rounding on purpose

--- starter
import torch

def draw(p, u):
    raise NotImplementedError

--- solution
import torch

def draw(p, u):
    ends = p.cumsum(0)                 # where each piece of the ruler ends
    ends = ends / ends[-1]             # the last end is exactly 1, so u < 1 always lands
    return torch.searchsorted(ends, u, right=True)

--- tests
def test_ruler():
    p = torch.tensor([.5, .25, .25])
    u = torch.tensor([0., .3, .5, .7, .75, .99])
    eq(draw(p, u).tolist(), [0, 0, 1, 1, 2, 2], 'draw([.5, .25, .25], [0, .3, .5, .7, .75, .99])')

def test_frequencies():
    p = torch.tensor([.1, .2, .7])
    ids = draw(p, torch.rand(20000))
    close(torch.bincount(ids, minlength=3) / 20000., p, tol=.02, msg='how often each class appears')

def hidden_zero_weight():
    ids = draw(torch.tensor([0., 1., 0., 1., 0.]), torch.tensor([0., .2, .5, .9]))
    eq(ids.tolist(), [1, 1, 3, 3], 'classes 0, 2 and 4 have weight 0')

def hidden_not_normalised():
    eq(draw(torch.tensor([2., 6.]), torch.tensor([.1, .24, .26, .9])).tolist(), [0, 0, 1, 1], 'weights 2 and 6')

def hidden_top_of_the_ruler():
    p = torch.full((1000,), 1e-3)
    top = torch.tensor([1 - 2 ** -24])         # the largest float32 below 1
    true(draw(p, top).item() <= 999, 'u just below 1 fell off the end. Rounding makes the last cumulative sum slightly different from 1.', 'numerics')

def hidden_no_loop():
    n = ops(lambda: draw(torch.rand(50), torch.rand(500)))
    true(n < 40, 'This uses %d tensor operations for 500 draws.' % n, 'perf')

--- hints
- `p.cumsum(0)` gives the right-hand end of every piece.
- You want the first piece whose end is *greater than* `u`. That is `searchsorted(ends, u, right=True)`.
- Divide by the last cumulative sum. It handles weights that do not sum to 1, and rounding.

--- why
Class $i$ owns the interval from $F_{i-1}$ to $F_i$, where $F_i = \sum_{j\le i} p_j$. Its length is $p_i$, and an even $u$ lands in an interval with a probability equal to its length. This is **inverse transform sampling**.

--- walkthrough
A class with weight 0 has an interval of length 0. With `right=True`, a point on a boundary goes to the piece that starts there, so empty pieces are skipped. Dividing by `ends[-1]` makes the final end exactly 1, whatever rounding did before.

--- mistakes
- [index] Leaving out `right=True`. Then `u = 0` chooses class 0 even when its weight is 0.
- [numerics] Trusting that a cumulative sum of probabilities ends at 1.

--- faster
`torch.multinomial(p, N, replacement=True)` does all of this in one call.

--- further
- Sample from an exponential distribution: solve $u = 1 - e^{-x}$ for $x$.

--- wrong logic
import torch
def draw(p, u):
    ends = p.cumsum(0)
    return torch.searchsorted(ends / ends[-1], u)

=== problem close-enough
title: Equal enough
node: digits.py
stage: component
load: 2/1
minutes: 8
tags: numerics logic

--- brief
Write `is_close(a, b, rel=1e-6, tiny=1e-9)` for two ordinary Python floats. It answers True if the difference is at most

- `rel` times the larger of $|a|$ and $|b|$, **or**
- `tiny`

whichever allows more. The relative part handles large numbers, the absolute part handles numbers next to zero.

Two special values: infinity is close to itself, and `nan` ("not a number") is close to nothing, not even to `nan`.

Do not use `math.isclose` or `torch.isclose`.

--- goals
- Compare floats by relative error
- Think about zero, infinity and nan

--- starter
def is_close(a, b, rel=1e-6, tiny=1e-9):
    return a == b

--- solution
def is_close(a, b, rel=1e-6, tiny=1e-9):
    if a == b:                      # also covers two equal infinities
        return True
    if abs(a) == float('inf') or abs(b) == float('inf'):
        return False
    return abs(a - b) <= max(rel * max(abs(a), abs(b)), tiny)

--- tests
def test_classic():
    true(is_close(0.1 + 0.2, 0.3), '0.1 + 0.2 should be close to 0.3.', 'numerics')
    true(not is_close(1.0, 1.1), '1.0 and 1.1 are not close.')

def test_large_numbers():
    true(is_close(1e12, 1e12 + 1), '1e12 and 1e12 + 1 agree to 12 digits. Use the relative error.', 'numerics')
    true(not is_close(1e-3, 2e-3), 'One of these is twice the other.', 'numerics')

def test_near_zero():
    true(is_close(0.0, 1e-12), 'Nothing is relatively close to 0, so the absolute part has to decide.', 'numerics')

def hidden_symmetric():
    eq(is_close(1.0, 1.0 + 1.0000005e-6), is_close(1.0 + 1.0000005e-6, 1.0), 'swapping a and b')
    true(is_close(-5.0, -5.0000001), 'Negative numbers: take absolute values before scaling the tolerance.', 'sign')

def hidden_special_values():
    inf, nan = float('inf'), float('nan')
    true(is_close(inf, inf), 'inf is close to inf.', 'numerics')
    true(not is_close(inf, 1.0), 'inf is not close to 1.', 'numerics')
    true(not is_close(nan, nan), 'nan is close to nothing.', 'numerics')

--- hints
- The allowed difference is `max(rel * max(abs(a), abs(b)), tiny)`.
- `inf - inf` is `nan`, and every comparison with `nan` is False. Treat equality first.
- With `b = inf` the allowed difference is also infinite, so everything would pass. Exclude that case.

--- why
Rounding error is relative: a float near $10^{12}$ carries an error near $10^{12}\cdot 10^{-16}$. A fixed tolerance is far too strict for large numbers and far too loose for small ones. Next to zero the relative rule breaks down, because $|a - 0| \le \epsilon\,|a|$ is never true.

--- walkthrough
`a == b` first is not laziness. It is the only comparison that gives the right answer for two infinities. A `nan` fails every test on its way and ends in False.

--- mistakes
- [numerics] Only `abs(a - b) < 1e-6`. Then 1e-7 and 3e-7 count as equal.
- [sign] `rel * max(a, b)` is negative for negative numbers, and nothing is close any more.

--- faster
For tensors use `torch.allclose(a, b, rtol=..., atol=...)`. It adds the two tolerances instead of taking the larger.

--- wrong numerics
def is_close(a, b, rel=1e-6, tiny=1e-9):
    return abs(a - b) < 1e-6

=== problem kahan-sum
title: Do not lose the small change
node: digits.py
also: digits.math
stage: scratch
load: 3/2
minutes: 14
tags: numerics sign

--- brief
Add 1 to 100 000 000 in `float32` and nothing happens: the 1 is rounded away. Do that a thousand times and you have lost 1000.

Write `careful_sum(x)` for a one-dimensional `float32` tensor. Go through the numbers with a loop and keep **every** intermediate value in `float32`. The trick is a second variable that remembers what the last addition lost:

- subtract the remembered error from the next number before adding it
- after adding, find out what was lost: `(new_total - total) - corrected_number`

Return a `float32` tensor with no axes. Do not convert to `float64`.

--- goals
- Recover a rounding error with plain arithmetic
- See that the order of float operations matters

--- starter
import torch

def careful_sum(x):
    total = torch.zeros((), dtype=torch.float32)
    for v in x:
        total = total + v
    return total

--- solution
import torch

def careful_sum(x):
    total = torch.zeros((), dtype=torch.float32)
    lost = torch.zeros((), dtype=torch.float32)
    for v in x:
        y = v - lost                  # give back what was lost last time
        new = total + y               # low digits of y may disappear here
        lost = (new - total) - y      # what arrived, minus what should have arrived
        total = new
    return total

--- tests
def test_simple():
    close(careful_sum(torch.tensor([1., 2., 3.5])), torch.tensor(6.5), msg='1 + 2 + 3.5')

def test_big_then_small():
    x = torch.cat([torch.tensor([1e8]), torch.ones(1000), torch.tensor([-1e8])])
    got = careful_sum(x)
    true(got.dtype == torch.float32, 'Stay in float32.', 'dtype')
    true(abs(got.item() - 1000) < 1, 'The sum should be 1000, got %g. The ones were rounded away.' % got.item(), 'numerics')

def hidden_many_tenths():
    x = torch.full((5000,), 0.1)
    want = x.double().sum().item()
    true(abs(careful_sum(x).item() - want) < 1e-4, 'Errors pile up over 5000 terms.', 'numerics')

def hidden_empty():
    close(careful_sum(torch.zeros(0)), torch.tensor(0.), msg='an empty sum')

--- hints
- `new - total` is how much *really* arrived in the total.
- Subtract what *should* have arrived, `y`. The result is the error, with its sign.
- Next round, use `v - lost`. If too little arrived, `lost` is negative, and subtracting it adds the missing part.

--- why
In exact arithmetic, $(s + y) - s - y = 0$. In floats it equals the rounding error, exactly. **Kahan summation** feeds that error back, so the total error stays near one rounding step instead of growing with the number of terms.

--- walkthrough
Take $10^8 + 1$. The gap between `float32` numbers is 8 there, so `new == total` and `lost = 0 - 1 = -1`. Next round `y = 1 - (-1) = 2`. The debt grows until it is large enough to move the total.

--- mistakes
- [sign] `lost = y - (new - total)` has the opposite sign. The correction then pushes the total the wrong way.
- [numerics] Simplifying `(new - total) - y` on paper to 0. An optimising compiler may do the same.

--- faster
`x.sum()` adds in pairs like a tournament, so its error grows only with $\log n$. The simplest cure is to accumulate in `float64`. Optimisers that train in `float16` use Kahan's trick when even that is too expensive.

--- wrong numerics
import torch
def careful_sum(x):
    total, lost = torch.zeros(()), torch.zeros(())
    for v in x:
        y = v - lost
        new = total + y
        lost = y - (new - total)
        total = new
    return total

=== problem bytes-and-flops
title: Will it fit, and how long will it take?
node: trade.py
stage: component
load: 1/1
minutes: 7
tags: math

--- brief
Three estimates that you will make for the rest of your career. Plain Python, no torch.

- `tensor_mib(shape, bits)`: the size in MiB of a tensor. `shape` is a tuple, `bits` is the number of bits per value. 1 byte is 8 bits, 1 MiB is $2^{20}$ bytes.
- `matmul_flops(m, k, n)`: the number of additions and multiplications for an $(m, k)$ matrix times a $(k, n)$ matrix. Count 2 per term: one multiplication and one addition.
- `seconds(flops, per_second, efficiency)`: how long that takes on a device that promises `per_second` operations and reaches the fraction `efficiency` of them.

--- goals
- Estimate memory and time before running anything

--- starter
def tensor_mib(shape, bits):
    raise NotImplementedError

def matmul_flops(m, k, n):
    raise NotImplementedError

def seconds(flops, per_second, efficiency):
    raise NotImplementedError

--- solution
def tensor_mib(shape, bits):
    count = 1
    for length in shape:
        count *= length
    return count * bits / 8 / 2**20

def matmul_flops(m, k, n):
    return 2 * m * k * n

def seconds(flops, per_second, efficiency):
    return flops / (per_second * efficiency)

--- tests
def test_memory():
    got = tensor_mib((1024, 1024), 32)
    true(got != 32.0, 'This is the size in megabits. One byte has 8 bits.', 'math')
    eq(got, 4.0, 'a 1024 x 1024 float32 matrix')
    eq(tensor_mib((1024, 1024), 4), 0.5, 'the same matrix in 4 bits')

def test_flops():
    eq(matmul_flops(2, 3, 4), 48, 'matmul_flops(2, 3, 4)')

def hidden_scalar_and_batch():
    eq(tensor_mib((8, 1024, 1024), 16), 16.0, 'a batch of 8 in float16')
    eq(tensor_mib((), 32) * 2**20, 4.0, 'a single number has the empty shape and takes 4 bytes')

def hidden_time():
    close(seconds(matmul_flops(4096, 4096, 4096), 1e13, 0.5), 0.0274878, msg='4096 cubed at 10 TFLOP/s and 50%')

--- hints
- The number of values is the product of all lengths. Start from 1, not from 0.
- Every one of the $m \cdot n$ outputs is a sum of $k$ products.

--- why
$$\mathrm{FLOP} = 2\,m\,k\,n$$

Doubling all three sizes makes the work 8 times larger, but the memory only 4 times. That gap is why large matrix products keep a chip busy, while small ones mostly wait for memory.

--- walkthrough
An efficiency of 100% never happens. Real training reaches between 30% and 60% of the number in the data sheet, so an estimate without that factor is a promise you will break.

--- mistakes
- [math] Forgetting the 8 bits per byte.
- [math] Starting the product at 0, which makes every tensor free.

--- wrong math
def tensor_mib(shape, bits):
    count = 1
    for length in shape:
        count *= length
    return count * bits / 2**20
def matmul_flops(m, k, n): return 2 * m * k * n
def seconds(flops, per_second, efficiency): return flops / (per_second * efficiency)

=== problem first-repeat
title: The first repeat, without comparing everything
node: trade.py
also: compose.py
stage: optimize
load: 2/1
minutes: 8
tags: perf logic

--- brief
`first_repeat(items)` returns the first item that has already appeared earlier in the list, or `None` if there is none. For `[3, 1, 4, 1, 3]` that is `1`: the second 1 comes before the second 3.

The starter is correct and compares each item with all earlier ones. For a million training documents that is half a trillion comparisons. Make the work grow **in proportion** to the number of items.

The tests count how often two items are compared.

--- goals
- Spend memory to save time
- Know what a set is good at

--- starter
def first_repeat(items):
    for i in range(len(items)):
        for j in range(i):
            if items[i] == items[j]:
                return items[i]
    return None

--- solution
def first_repeat(items):
    seen = set()
    for x in items:
        if x in seen:
            return x
        seen.add(x)
    return None

--- tests
class Doc:
    compared = 0
    def __init__(self, k):
        self.k = k
    def __eq__(self, other):
        Doc.compared += 1
        return self.k == other.k
    def __hash__(self):
        return hash(self.k)

def test_values():
    eq(first_repeat([3, 1, 4, 1, 3]), 1, 'first_repeat([3, 1, 4, 1, 3])')
    eq(first_repeat([1, 2, 3]), None, 'no repeat')

def test_work_grows_slowly():
    Doc.compared = 0
    first_repeat([Doc(i) for i in range(400)])
    true(Doc.compared < 2000, '%d comparisons for 400 items. Do not search through the earlier items one by one.' % Doc.compared, 'perf')

def hidden_text():
    eq(first_repeat('the quick brown fox'.split() + ['the']), 'the', 'works for words too')

def hidden_empty():
    eq(first_repeat([]), None, 'an empty list')

--- hints
- You keep asking "have I seen this before?". Which container answers that without a search?
- `seen = set()`, `seen.add(x)`, and `x in seen` takes the same time for ten items or ten million.

--- why
All pairs cost $n(n-1)/2$ comparisons. A set computes a number from the item (its **hash**) and looks directly in the right drawer, so each question costs about one step, and the total grows like $n$.

--- walkthrough
You pay with memory: the set holds every item seen so far. Store it or compute it again: the same trade returns as the key-value cache of a language model.

--- mistakes
- [perf] Using a list for `seen`. `x in some_list` looks harmless and searches from the front each time.
- [logic] Counting items first and returning the first with a count above 1. For the example that gives 3.

--- wrong perf
def first_repeat(items):
    seen = []
    for x in items:
        if x in seen:
            return x
        seen.append(x)
    return None

--- wrong logic
def first_repeat(items):
    counts = {}
    for x in items:
        counts[x] = counts.get(x, 0) + 1
    for x in items:
        if counts[x] > 1:
            return x
    return None

=== problem even-shards
title: Share the work fairly
node: split.py
also: view.py
stage: component
load: 2/1
minutes: 9
tags: index math

--- brief
`world` workers share `n` examples. Worker `rank` (counted from 0) takes one unbroken stretch.

Write `shard(n, world, rank)`, which returns `(start, stop)` so that `data[start:stop]` is the part of this worker:

- together the shards cover every example exactly once, in order
- the sizes differ by at most 1, and the larger shards come first

`shard(10, 4, rank)` gives `(0, 3)`, `(3, 6)`, `(6, 8)`, `(8, 10)`.

Each worker computes only its own numbers. No loops over the other workers.

--- goals
- Distribute a remainder
- Compute a position directly instead of adding up

--- starter
def shard(n, world, rank):
    size = n // world          # whole-number division
    return rank * size, (rank + 1) * size

--- solution
def shard(n, world, rank):
    size, extra = divmod(n, world)               # 10 = 4 * 2 + 2
    start = rank * size + min(rank, extra)
    return start, start + size + (1 if rank < extra else 0)

--- tests
def test_example():
    eq([shard(10, 4, r) for r in range(4)], [(0, 3), (3, 6), (6, 8), (8, 10)], 'shard(10, 4, rank)')

def test_even_split():
    eq([shard(8, 2, r) for r in range(2)], [(0, 4), (4, 8)], 'shard(8, 2, rank)')

def hidden_covers_everything():
    for n in range(0, 40):
        for world in (1, 3, 7, 8):
            parts = [shard(n, world, r) for r in range(world)]
            got = [i for a, b in parts for i in range(a, b)]
            true(got == list(range(n)), 'n=%d, world=%d: the shards do not cover every example exactly once.' % (n, world), 'index')
            sizes = [b - a for a, b in parts]
            true(max(sizes) - min(sizes) <= 1, 'n=%d, world=%d: the sizes are %s.' % (n, world, sizes), 'math')

--- hints
- `divmod(10, 4)` is `(2, 2)`: everybody gets 2, and 2 are left over. The first two workers take one more.
- Worker `rank` starts after `rank` full shards, plus one for each earlier worker that took an extra.
- The number of earlier workers with an extra is `min(rank, extra)`.

--- why
With $n = q\,w + r$, worker $k$ starts at $k q + \min(k, r)$. All workers finish a step together, so the slowest one sets the pace. Uneven shards mean that everybody waits for the largest.

--- walkthrough
No worker has to ask another one. From `n`, `world` and its own `rank`, each knows its place. Distributed training is built on such agreements without communication.

--- mistakes
- [index] Dropping the remainder. The last `n % world` examples are never seen.
- [math] Giving the whole remainder to the last worker. With 15 examples and 8 workers it gets 8 and the others get 1.

--- wrong index
def shard(n, world, rank):
    size = -(-n // world)
    return rank * size, (rank + 1) * size

--- wrong math
def shard(n, world, rank):
    size = n // world
    return rank * size, n if rank == world - 1 else (rank + 1) * size

=== problem prefetch-thread
title: A loader that works ahead
node: split.py
also: trade.py compose.py
stage: scratch
load: 4/3
minutes: 22
tags: logic perf

--- brief
Write `prefetch(source, size)`. It yields the items of `source` in the same order, while a second **thread** already fetches the next ones.

- the thread puts items into a `queue.Queue(maxsize=size)`, so it stops working when `size` items are waiting
- any item is allowed, also `None`
- if `source` raises an exception, the consumer must receive that exception after the items that came before it. A loader that dies silently leaves the training waiting for ever.

Tools: a function that contains `yield` is a **generator**: it hands out one value, pauses, and goes on when the next one is requested. `q.put(x)` waits while the queue is full, `q.get()` waits while it is empty. `threading.Thread(target=f, daemon=True).start()` runs `f()` in the background.

--- goals
- Connect two stations with a bounded queue
- Mark the end and pass on errors
- Limit memory by making the producer wait

--- starter
import queue
import threading

def prefetch(source, size):
    q = queue.Queue(maxsize=size)

    def work():
        pass        # runs in the thread: fetch and put

    # start the thread, then get and yield until the end

--- solution
import queue
import threading

def prefetch(source, size):
    q = queue.Queue(maxsize=size)

    def work():
        try:
            for item in source:
                q.put(('item', item))
            q.put(('end', None))
        except Exception as e:
            q.put(('error', e))

    threading.Thread(target=work, daemon=True).start()
    while True:
        kind, value = q.get()
        if kind == 'end':
            return
        if kind == 'error':
            raise value
        yield value

--- tests
import time

def collect(gen):
    true(hasattr(gen, '__next__'), 'prefetch should be a generator: use yield.', 'api')
    return list(gen)

def test_same_items_same_order():
    eq(collect(prefetch(range(20), 3)), list(range(20)), 'the items')

def test_none_is_an_item():
    eq(collect(prefetch(iter([1, None, 2]), 2)), [1, None, 2], 'None in the middle')

def test_runs_in_another_thread():
    ids = []
    def src():
        for i in range(3):
            ids.append(threading.get_ident())
            yield i
    collect(prefetch(src(), 2))
    true(threading.get_ident() not in ids, 'The source was read by the main thread, so nothing happens ahead of time.', 'perf')

def hidden_bounded():
    made = []
    def src():
        for i in range(100):
            made.append(i)
            yield i
    g = prefetch(src(), 3)
    next(g)
    time.sleep(0.15)
    true(len(made) <= 6, '%d batches were prepared although only 3 may wait. The queue has no limit.' % len(made), 'perf')
    true(len(made) >= 3, 'Only %d batches were prepared while the consumer was busy. Nothing works ahead.' % len(made), 'perf')

def hidden_errors_arrive():
    def src():
        yield 1
        raise ValueError('broken file')
    got = []
    try:
        for x in prefetch(src(), 2):
            got.append(x)
    except ValueError:
        got.append('error')
    eq(got, [1, 'error'], 'one good item, then the exception')

--- hints
- The consumer has to tell three messages apart: an item, the end, an error. Put pairs into the queue, such as `('item', x)`.
- Wrap the loop in the thread in `try` and `except Exception as e`, and put `e` into the queue.
- The consumer: `while True`, get a pair, then `return`, `raise value` or `yield value`.

--- why
With a preparation time $a$ and a computing time $b$, taking turns costs $a + b$ per step. Working ahead costs $\max(a, b)$. The queue length does not change the average. It absorbs irregular delays, at the price of `size` batches in memory.

--- walkthrough
A bare `None` as the end mark would confuse the end with an item, so each message carries its kind. An exception in a thread does not reach the main thread by itself. `daemon=True` lets the program exit although the producer may still be waiting at a full queue.

--- mistakes
- [logic] Using `None` as the end mark. The first `None` in the data ends the training early.
- [perf] A queue without `maxsize`. If training is slower than loading, memory fills up.
- [logic] Not catching errors in the thread. The consumer waits at `q.get()` for ever.

--- faster
`DataLoader(num_workers=k, prefetch_factor=2)` does the same with processes. They also help when the preparation itself is heavy Python code.

--- wrong perf
import queue
import threading
def prefetch(source, size):
    items = list(source)
    for x in items:
        yield x

--- wrong logic
import queue
import threading
def prefetch(source, size):
    q = queue.Queue(maxsize=size)
    def work():
        try:
            for x in source:
                q.put(x)
        except Exception:
            pass
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while True:
        x = q.get()
        if x is None:
            return
        yield x

=== problem write-the-test
title: Write the test that catches them all
node: measure.py
also: digits.py score.math
stage: component
load: 3/2
minutes: 15
tags: logic numerics

--- brief
This time you write the judge. `check_softmax(fn)` receives a function that claims to turn scores of shape $(\ax{B}, \ax{V})$ into probabilities. Return `True` if it behaves correctly, and `False` if it does not.

You may not compare with `torch.softmax`. Pretend that no reference exists. Use facts instead:

- nothing is negative, and each **row** sums to 1
- in a row, a clearly higher score gets a higher probability
- adding the same number to a whole row changes nothing
- scores of 1000 do not produce `nan` or `inf`

The hidden tests give you two correct functions and five broken ones.

--- goals
- Find invariants that separate right from wrong
- Choose inputs that provoke failure
- Avoid false alarms from rounding

--- starter
import torch

def check_softmax(fn):
    z = torch.tensor([[1., 2., 3.]])
    return bool(fn(z).sum() == 1)

--- solution
import torch

def check_softmax(fn):
    g = torch.Generator().manual_seed(0)
    for scale in (1., 5., 1000.):
        z = torch.randn(6, 4, generator=g) * scale            # B != V exposes a wrong axis
        p = fn(z)
        if p.shape != z.shape or not torch.isfinite(p).all():
            return False
        if (p < 0).any() or not torch.allclose(p.sum(1), torch.ones(6), atol=1e-4):
            return False
        if scale == 1.:
            lo, hi = z.argmin(1), z.argmax(1)
            rows = torch.arange(6)
            if not (p[rows, hi] > p[rows, lo] + 1e-3).all():
                return False
            if not torch.allclose(fn(z + 3), p, atol=1e-4):
                return False
    return True

--- tests
def _good(z):
    e = (z - z.max(1, keepdim=True).values).exp()
    return e / e.sum(1, keepdim=True)

BROKEN = [
    ('divides by the sum without exp', lambda z: z / z.sum(1, keepdim=True)),
    ('normalises over the batch instead of the classes', lambda z: z.softmax(0)),
    ('ranks the classes in reverse', lambda z: (-z).softmax(1)),
    ('squares the scores, so adding a constant changes the result', lambda z: (z ** 2 + 1e-9) / (z ** 2 + 1e-9).sum(1, keepdim=True)),
    ('overflows for large scores', lambda z: z.exp() / z.exp().sum(1, keepdim=True)),
]

def test_accepts_torch():
    true(check_softmax(lambda z: z.softmax(1)) is True, 'A correct softmax was rejected. Do you compare floats with == ?', 'numerics')

def test_catches_missing_exp():
    true(check_softmax(BROKEN[0][1]) is False, 'You accepted a function that ' + BROKEN[0][0] + '.')

def hidden_accepts_handwritten():
    true(check_softmax(_good) is True, 'A second correct version was rejected.', 'numerics')

def hidden_catches_every_bug():
    for name, fn in BROKEN:
        true(check_softmax(fn) is False, 'You accepted a function that ' + name + '.', 'logic')

def hidden_returns_a_bool():
    true(isinstance(check_softmax(lambda z: z.softmax(1)), bool), 'Return True or False, not a tensor.', 'api')

--- hints
- One small example with positive scores lets most bugs through. Use random scores, positive and negative, and a shape with $B \ne V$.
- Compare floats with `torch.allclose(..., atol=1e-4)`.
- Test the order with the largest and the smallest score in each row, the shift with `fn(z + 3)`, and stability with scores around 1000.

--- why
Each fact rules out a family of mistakes. Together they nearly determine the function. If only score *differences* matter and the ratio of two probabilities depends on nothing else, you are close to

$$\frac{p_i}{p_j} = e^{z_i - z_j}$$

--- walkthrough
$B \ne V$ is deliberate: with a square input, normalising over the wrong axis is harder to notice. Large scores are used only for the checks that can hold there. At scale 1000 most probabilities round to exactly 0, so a strict order would raise false alarms.

--- mistakes
- [numerics] Testing `sum == 1` exactly, which rejects correct code.
- [logic] Only positive scores. Dividing by the sum survives that test.

--- further
- Write `check_shuffle(fn)` for a function that shuffles `(X, y)`.
- Add a broken function that your own check still accepts, then improve the check.

--- wrong numerics
import torch
def check_softmax(fn):
    z = torch.randn(200, 7)
    p = fn(z)
    return bool((p.sum(1) == 1).all() and (p >= 0).all())

--- wrong logic
import torch
def check_softmax(fn):
    z = torch.randn(6, 4)
    p = fn(z)
    return bool((p >= 0).all() and torch.allclose(p.sum(1), torch.ones(6), atol=1e-4))
