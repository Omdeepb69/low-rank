=== session same-meaning-same-place
title: Teach a network with captions, then with nothing
teaches: embed.multi average.multi
minutes: 30
hook: A label is one word out of a thousand. A caption is a whole sentence, and the web holds billions of them for free.

--- predict
q: You have 400 million images with captions from the web. How do you use the text to train an image network?
- [ ] Predict the caption word by word :: This works, and it was tried first. It is slow, because the network must also learn which of many possible wordings was used. | concept
- [x] Learn **which** caption belongs to **which** image in a batch :: Much easier, and enough. To match them, the image vector must hold what the sentence says, and the wording does not matter.
- [ ] Turn each caption into one of 1000 classes :: You would throw away most of what the captions say, and the network could never learn a new class. | concept

--- text
This is **CLIP**. Two encoders, one for images and one for text, end in the same space. The rule is short: vectors of a matching pair should point the same way, all other pairs should not.

Take a batch of $\ax{B}$ pairs, normalise all vectors, and build the table of all cosines. The right answers are on the diagonal.

--- shapes
q: Follow the table through the loss.
why: Row $i$ is a classification problem: which of the 256 captions belongs to image $i$? Column $j$ asks the same for caption $j$. The batch itself supplies the wrong answers.
img = F.normalize(torch.randn(256, 512), dim=1)
txt = F.normalize(torch.randn(256, 512), dim=1)
table = img @ txt.T -> 256, 256
target = torch.arange(256) -> 256
per_image = F.cross_entropy(100 * table, target, reduction='none') -> 256
per_text = F.cross_entropy(100 * table.T, target, reduction='none') -> 256

--- number
q: At the start the encoders are random and all cosines are about equal. What is the loss for a batch of 256 pairs, in nats?
answer: 5.545
tol: 0.02
why: Guessing among 256 captions costs $\log 256 = 5.55$. The starting loss depends on the batch size. So you must not compare losses between runs with different batches.

--- predict
q: Cosines lie between $-1$ and 1. Suppose the table is perfect: 1 on the diagonal, 0 elsewhere. What does softmax give the right caption among 256, if you use the cosines directly as logits?
- [ ] Nearly 1 :: Softmax sees **differences**, and a difference of 1 is small. | math
- [x] About 1% :: $e^1/(e^1 + 255) = 0.0105$. Therefore the cosines are multiplied by a learned scale, up to 100. Then a difference of 0.05 already matters.
- [ ] Exactly 1/256 :: That would need equal logits. | math

--- code title="Learn digits from their names, never from class ids"
import torch, torch.nn as nn, torch.nn.functional as F, lab
torch.manual_seed(0)
x, y = lab.digits(); xt, yt = lab.digits('test')
names = 'zero one two three four five six seven eight nine'.split()
forms = ['the number {}', 'a {} written by hand', 'someone wrote {}', '{}']
vocab = {w: i for i, w in enumerate(sorted({w for f in forms for n in names for w in f.format(n).split()}))}

image = nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32))
table = nn.EmbeddingBag(len(vocab), 32)                                    # a text encoder: the mean of word vectors
def text(captions):
    bags = [torch.tensor([vocab[w] for w in c.split()]) for c in captions]
    return table(torch.cat(bags), torch.tensor([0] + [len(b) for b in bags[:-1]]).cumsum(0))

scale = nn.Parameter(torch.tensor(2.))                                     # logits = e^scale * cosine
opt = torch.optim.Adam([*image.parameters(), *table.parameters(), scale], lr=5e-3)
prompts = [f'the number {n}' for n in names]
def zero_shot():
    with torch.no_grad():
        W = F.normalize(text(prompts), dim=1)
        return ((F.normalize(image(xt), dim=1) @ W.T).argmax(1) == yt).float().mean().item()

for step in range(301):
    if step % 100 == 0:
        print(f'step {step:<4} zero-shot accuracy {zero_shot():.2f}   scale {scale.exp().item():.1f}')
    j = torch.randint(0, 1500, (64,))
    captions = [forms[torch.randint(0, 4, (1,)).item()].format(names[c]) for c in y[j].tolist()]
    logits = scale.exp() * F.normalize(image(x[j]), dim=1) @ F.normalize(text(captions), dim=1).T
    target = torch.arange(64)
    loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
    opt.zero_grad(); loss.backward(); opt.step()
print(f'final loss {loss.item():.2f}, guessing would cost {torch.tensor(64.).log().item():.2f}')

--- reflect
q: No classification layer was trained. Where do the class scores come from? And why does the loss stop near 1.9 and not near 0?
model: The scores are cosines between the image vector and the vectors of ten sentences. The sentences play the role of the weights of the last layer. For a new class you write a new sentence, as long as its words and its visual features occurred somewhere in training. The loss has a floor because a batch of 64 holds about six images of each digit. Their captions fit all six, so the best answer still guesses among about six, and log 6.4 is 1.86.

--- predict node="average.multi"
q: Now drop the text as well. You show a network two different crops of the same photo and demand: "give both the same vector". What is the easiest way to obey?
- [ ] Recognise the object in both crops :: That is what you hope for. There is a much cheaper way. | concept
- [x] Output the same vector for **every** image :: Perfect agreement, and nothing learned. This is called **collapse**, and every method without labels needs a way to prevent it.
- [ ] Memorise the photo :: More work than needed, and it does not follow from the rule. | concept

--- text
CLIP is safe because of the wrong pairs: equal vectors for everything would fail the test. Some methods do without wrong pairs. In **DINO** a student learns to predict the output of a **teacher** that sees another crop. The teacher is no other network, but the running average of the student's own weights. You know that average from Adam and from sampling in diffusion.

Two tricks keep it alive. **Centring** subtracts from the teacher what it says about all images. **Sharpening** makes its answers decisive.

--- code title="Two ways to collapse, and the balance between them" node="average.multi"
import copy, torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits()

def view(x):                                                 # another look at the same digits
    dy, dx = torch.randint(0, 3, (2,)).tolist()
    x = F.pad(x, (1,) * 4)[:, :, dy:8 + dy, dx:8 + dx]
    return x + .1 * torch.randn_like(x)

class Net(nn.Module):                                        # each image spreads its vote over 32 bins
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 32))
        self.bins = nn.Parameter(torch.randn(32, 32))
    def forward(self, x):
        return F.normalize(self.body(x), dim=1) @ F.normalize(self.bins, dim=1).T

def train(centring, sharpening, steps=250):
    torch.manual_seed(0)
    student = Net(); teacher = copy.deepcopy(student).requires_grad_(False)
    opt, centre = torch.optim.Adam(student.parameters(), lr=2e-3), torch.zeros(32)
    temp = .02 if sharpening else .1
    for _ in range(steps):
        b = x[torch.randint(0, 1500, (128,))]
        out = teacher(view(b))
        target = ((out - centre) / temp).softmax(1)
        loss = -(target * (student(view(b)) / .1).log_softmax(1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for a, c in zip(teacher.parameters(), student.parameters()):
                a.lerp_(c, .02)                              # the teacher follows slowly
            if centring:
                centre.lerp_(out.mean(0), .1)
    with torch.no_grad():
        return ((teacher(x) - centre) / temp).softmax(1)

choices = lambda p: (-(p * p.clamp(min=1e-9).log()).sum(-1)).exp()     # effective number of bins
print('                       bins used per image   bins used by all images')
for name, c, s in (('sharpening only', 0, 1), ('centring only', 1, 0), ('both', 1, 1)):
    p = train(c, s)
    print(f'{name:<18}{choices(p).mean().item():>18.1f}{choices(p.mean(0)).item():>24.1f}')
top = p.argmax(1)
for k in p.mean(0).topk(3).indices.tolist():
    print(f'digits in bin {k}:', y[top == k][:16].tolist())
same = sum(torch.bincount(y[top == k]).max().item() for k in top.unique()) / 1500
print('share of images whose bin is ruled by their own digit:', round(same, 2))

--- reflect node="average.multi"
q: Explain the first two rows, and then what the third row achieved without a single label.
model: With sharpening alone every image gets the same single bin: certain and useless. With centring alone every image is spread evenly over all bins: undecided and just as useless. Together each image chooses one or two bins, and different images choose different ones. The bins show a clear preference for certain digits, although no label was used. They are not classes, since 3 and 9 or 2 and 7 can share a bin when they look alike to the network.

--- number node="average.multi"
q: The teacher follows with $\theta_T \leftarrow 0.996\,\theta_T + 0.004\,\theta_S$. Over about how many recent steps does it average?
answer: 250
tol: 5
why: $1/(1 - 0.996) = 250$. If the teacher follows faster, the student chases its own noise. If it follows more slowly, the student learns from an outdated teacher.

--- lab embedding
Use cosine similarity. Place a point so that it is close to one group in direction but far away in distance. Say what normalising does to it, and why CLIP normalises.

--- problem clip-loss

--- problem zero-shot-head

--- problem momentum-teacher

=== session give-it-eyes
title: Give a language model eyes
teaches: shape.multi lookup.multi compose.multi
minutes: 32
hook: You have a model that reads and a model that sees. You connect them with two matrices, and the reader answers questions about pictures.

--- predict
q: A transformer block receives a tensor of shape $(\ax{B}, \ax{T}, \ax{C})$. How does it know that these vectors came from words?
- [ ] By the token ids :: The ids are gone after the embedding table. The blocks only ever see vectors. | concept
- [x] It does not :: So nothing stops you from putting in vectors that came from an image. They only have to have the right width and a **meaning the model understands**.
- [ ] By the causal mask :: The mask knows positions, not where a vector came from. | concept

--- text
Every modality becomes a list of vectors:

- **Images:** patches. A $336\times336$ image in patches of 14 gives $24\times24 = 576$ tokens.
- **Audio:** a spectrogram, which is an image of time against frequency, cut into short strips. Whisper turns 30 seconds into 1500 vectors.
- **Text:** token embeddings.

Put them in one row, and attention handles the rest.

--- shapes
q: Join one image and one question for a language model of width 1024.
why: The image encoder has its own width, 768. A projector translates it to the width of the language model. Then both lists are joined along the time axis.
patches = torch.randn(1, 576, 768)
project = nn.Sequential(nn.Linear(768, 1024), nn.GELU(), nn.Linear(1024, 1024))
eyes = project(patches) -> 1, 576, 1024
words = nn.Embedding(32000, 1024)(torch.randint(0, 32000, (1, 24))) -> 1, 24, 1024
x = torch.cat([eyes, words], dim=1) -> 1, 600, 1024

--- number
q: In that sequence of 600 tokens, what share of the positions is image, in percent?
answer: 96
tol: 0.5
unit: %
why: $576/600 = 96\%$. A picture is not worth a thousand words, but it costs as much. This is the reason for connectors that compress it.

--- predict node="lookup.multi"
q: There is another way: keep the text as the only sequence, and let every word **ask** the image. In the attention formula, what comes from where?
- [ ] Queries from the image, keys and values from the text :: Then you would get one result per patch. You want one per word. | concept
- [x] Queries from the text, keys and values from the image :: The output has the length of the queries, so it is one vector per word: a blend of patches that answers what this word asked for. This is **cross-attention**.
- [ ] All three from both, joined together :: That is the first design, with one long sequence. It works, and costs more. | concept

--- fill node="lookup.multi"
q: Write cross-attention with one head. Only two things differ from self-attention.
why: Keys and values are made from the image. The score table is no longer square: one row per word, one column per patch. No causal mask is needed, because the whole picture is there from the start.
import torch, torch.nn as nn
words, patches = torch.randn(2, 24, 64), torch.randn(2, 576, 64)
to_q, to_k, to_v = nn.Linear(64, 64), nn.Linear(64, 64), nn.Linear(64, 64)
q = to_q([[words]])
k, v = to_k([[patches]]), to_v(patches)
scores = q @ k.transpose(1, 2) / 64 ** 0.5
print('scores', tuple(scores.shape))
out = words + scores.softmax(dim=[[-1||2]]) @ v
print('out   ', tuple(out.shape))

--- number node="lookup.multi"
q: Count attention scores in one layer and one head for 576 patches and 24 words. The joined sequence computes $600^2$ scores. How many times fewer does cross-attention plus text self-attention compute ($24\cdot576 + 24^2$)?
answer: 25
tol: 0.5
why: $360\,000$ against $13\,824 + 576 = 14\,400$, a factor of 25. The price is new layers inside the language model. With joining, not a single layer of it has to change.

--- compare
| Connector | Tokens added | New weights | Example |
|---|---|---|---|
| Projector | all patches | small MLP | LLaVA |
| Learned queries | fixed, e.g. 64 | cross-attention | BLIP-2 |
| Cross-attention layers | none | in many blocks | Flamingo |

--- predict node="compose.multi"
q: You connect a trained image encoder and a trained language model by a fresh projector. What do you train **first**?
- [ ] Everything at once, it is one model :: The random projector sends noise into the language model, and the resulting gradients would damage the good weights. | concept
- [x] Only the projector, on simple image descriptions :: It has to learn a translation: into which word-like vectors does a picture go? Later you may unfreeze the language model with a small learning rate, and train on real conversations.
- [ ] Only the language model, so it gets used to images :: It would have to understand 576 random vectors. The projector is the cheaper place to fix that. | concept

--- code title="Teach it names, and it answers questions about parity" node="compose.multi"
import torch, torch.nn as nn, torch.nn.functional as F, lab
# words: 0-9 are the digits, 10 "name?", 11 "parity?", 12 "even", 13 "odd"
torch.manual_seed(0)
C = 48
table, pos, head = nn.Embedding(14, C), nn.Parameter(torch.randn(2, 1, C) * .1), nn.Linear(C, 14)
block = nn.TransformerEncoderLayer(C, 4, 128, 0.0)
def lm(first, question):                                     # reads two vectors, predicts the next word
    x = torch.stack([first, table(question)]) + pos
    return head(block(x)[-1])

d = torch.arange(10)                                         # 1. the language model learns from text only
words = torch.cat([d, d]); ask = torch.cat([d * 0 + 10, d * 0 + 11]); reply = torch.cat([d, 12 + d % 2])
lm_weights = [*table.parameters(), pos, *head.parameters(), *block.parameters()]
opt = torch.optim.Adam(lm_weights, lr=3e-3)
for _ in range(200):
    loss = F.cross_entropy(lm(table(words) + .1 * torch.randn(20, C), ask), reply)
    opt.zero_grad(); loss.backward(); opt.step()
print(f'language model on text: loss {loss.item():.3f}')
for p in lm_weights: p.requires_grad_(False)

x, y = lab.digits(); xt, yt = lab.digits('test')             # 2. only the projector learns, only from "name?"
see = nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, C))
def test(q, answer):
    return (lm(see(xt), torch.full((297,), q)).argmax(1) == answer).float().mean().item()
print(f'before    names {test(10, yt):.2f}   parity {test(11, 12 + yt % 2):.2f}')
opt = torch.optim.Adam(see.parameters(), lr=2e-3)
for _ in range(200):
    j = torch.randint(0, 1500, (64,))
    loss = F.cross_entropy(lm(see(x[j]), torch.full((64,), 10)), y[j])
    opt.zero_grad(); loss.backward(); opt.step()
print(f'after     names {test(10, yt):.2f}   parity {test(11, 12 + yt % 2):.2f}   (never trained on parity questions with images)')
near = F.normalize(see(xt), dim=1) @ F.normalize(table.weight[:10], dim=1).T
print(f'projected images closest to their own word: {(near.argmax(1) == yt).float().mean().item():.2f}')

--- reflect node="compose.multi"
q: The projector was trained only on "name?". Why can the model answer "parity?" about pictures?
model: The language model already knew that seven is odd. The projector had one way to make the frozen model say "seven": it had to produce a vector that acts like the word "seven". Once the picture is translated into that word, everything the model knows about the word applies to the picture. This is why training on plain descriptions gives models that can reason about images, and why their knowledge about images is limited by what the projector passes on.

--- bug node="compose.multi"
q: The training targets for "image, question, answer". The model should learn to answer, not to ask. Which line is wrong?
fix: target[:, :n_img + n_ask] = -100
why: Only the answer counts. Patches have no next word at all, and without the mask on the question the model spends its effort on predicting questions. Remember to shift by one as always: the first answer word is predicted from the last word of the question.
tag: mask
import torch, torch.nn.functional as F
n_img, n_ask, V = 4, 3, 50
text = torch.randint(0, V, (2, 8))                           # 3 question words, 5 answer words
target = torch.cat([torch.zeros(2, n_img).long(), text], 1)  # one target for each position
target[:, :n_img] = -100  #!
logits = torch.randn(2, n_img + 8, V)
loss = F.cross_entropy(logits[:, :-1].reshape(-1, V), target[:, 1:].reshape(-1), ignore_index=-100)
print((target[:, 1:] != -100).sum().item(), 'positions count')

--- problem splice-image-tokens

--- problem cross-attention-connector

--- problem vlm-from-scratch

=== session turn-up-the-prompt
title: Make the picture obey the prompt
teaches: noise.multi
minutes: 20
hook: A text-to-image model listens to the prompt, but politely. One line at sampling time makes it listen far more closely, and the same line can ruin the picture.

--- text
You already have all the parts of a text-to-image model. A **text encoder** (CLIP or a language model) turns the prompt into vectors. A **denoiser** works in the latent space of an autoencoder. In each block it reads the prompt by cross-attention, next to the time embedding. The **decoder** turns the final latent into pixels.

What is new is a problem: trained this way, the model often follows the prompt only loosely.

--- predict
q: Why would a perfectly trained conditional model ignore half of a prompt?
- [ ] The text encoder is too small :: It can be a reason, but the effect remains with large encoders. | concept
- [x] It copies the data, and captions on the web describe their images loosely :: The model reproduces the true $p(\text{image} \mid \text{caption})$. You want something else: images for which the caption fits **especially** well.
- [ ] The number of steps is too small :: More steps follow the learned distribution more exactly, including its loose captions. | concept

--- text
Ask the network twice: once with the prompt, once without. The difference is a direction: "what the prompt changes". Go further along it than the model would:

$$\epsilon = \epsilon_{\varnothing} + w\,(\epsilon_{\text{prompt}} - \epsilon_{\varnothing})$$

This is **classifier-free guidance**. $w = 1$ is the ordinary model. Images are commonly made with $w$ between 3 and 8.

--- number
q: For one pixel $\epsilon_\varnothing = 0.2$ and $\epsilon_{\text{prompt}} = 0.3$. What is the guided prediction for $w = 5$?
answer: 0.7
tol: 0.001
why: $0.2 + 5\cdot(0.3 - 0.2) = 0.7$. This lies outside the range between the two predictions. Guidance is extrapolation and not a blend, and that is where its side effects come from.

--- predict
q: How does **one** network learn to predict without a prompt?
- [ ] You train a second network without prompts :: Possible, and it doubles the cost. | concept
- [x] In training, the prompt is replaced by an empty one in about 10% of the cases :: The empty prompt then means "any image". One set of weights holds both models.
- [ ] You set the prompt vectors to zero while sampling :: The network has never seen this input, so its answer would mean nothing. It has to be part of the training. | concept

--- code title="Digits on demand, at four strengths"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); x = x.flatten(1) * 2 - 1
torch.manual_seed(0)
judge = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
opt = torch.optim.Adam(judge.parameters(), lr=3e-3)
for _ in range(300):
    j = torch.randint(0, 1500, (128,))
    loss = F.cross_entropy(judge(x[j]), y[j]); opt.zero_grad(); loss.backward(); opt.step()

class Net(nn.Module):
    def __init__(self, D=128):
        super().__init__()
        self.label, self.time, self.enter = nn.Embedding(11, D), nn.Linear(9, D), nn.Linear(64, D)
        self.body = nn.Sequential(nn.SiLU(), nn.Linear(D, D), nn.SiLU(), nn.Linear(D, 64))
    def forward(self, x, t, y):
        w = torch.cat([t[:, None]] + [f(t[:, None] * k) for k in (2., 4., 8., 16.) for f in (torch.sin, torch.cos)], 1)
        return self.body(self.enter(x) + self.time(w) + self.label(y))

net = Net(); opt = torch.optim.Adam(net.parameters(), lr=2e-3)
for _ in range(250):
    j = torch.randint(0, 1500, (128,))
    x1, x0, t = x[j], torch.randn(128, 64), torch.rand(128)
    label = torch.where(torch.rand(128) < .15, torch.full((128,), 10), y[j])     # 10 means "no label"
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    loss = F.mse_loss(net(xt, t, label), x1 - x0)
    opt.zero_grad(); loss.backward(); opt.step()

want = torch.arange(10).repeat_interleave(60)
free = torch.full_like(want, 10)
with torch.no_grad():
    for w in (0., 1., 2., 8.):
        torch.manual_seed(1)
        z = torch.randn(600, 64)
        for i in range(30):
            t = torch.full((600,), i / 30)
            a, b = net(z, t, free), net(z, t, want)
            z = z + (a + w * (b - a)) / 30
        hit = (judge(z).argmax(1) == want).float().mean()
        out = (z.abs() > 1.2).float().mean().item()
        print(f'w = {w:<4} judged correct {hit:.2f}   pixels out of range {out:.2f}')
    lab.show(z[::12][:50].view(5, 10, 8, 8).permute(0, 2, 1, 3).reshape(40, 80), 'w = 8')

--- reflect
q: The judge is a classifier trained on real digits. What do you gain from $w = 1$ to $w = 2$, and what happens at $w = 8$ that the judge does not notice?
model: From 1 to 2 the judge recognises all samples instead of about nine in ten. At 8 the judge is still happy, but most pixels have left the range of real images: the pictures are oversaturated. The judge measures whether the prompt was followed, not whether the picture looks real. You always need two measurements, one for each.

--- predict
q: You use guidance with 30 steps. How many evaluations of the network does one image need?
- [ ] 30 :: Every step needs both predictions. | perf
- [x] 60, usually as 30 calls with a batch of two :: Guidance doubles the cost of sampling. Distilled models learn the guided result directly and need only one evaluation per step.
- [ ] 240 for $w = 8$ :: $w$ is only a factor in the formula and costs nothing. | concept

--- reflect
q: A "negative prompt" such as "blurry" takes the place of the empty prompt. What does the formula do then?
model: It starts from the prediction for "blurry" and walks past the prediction for the real prompt. So it moves in the direction from blurry to prompt, away from whatever the negative prompt describes. No new training is needed, because the formula only needs two predictions.

--- problem classifier-free-guidance
