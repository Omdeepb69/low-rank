=== paper paper-clip
title: Learning Transferable Visual Models From Natural Language Supervision
authors: Radford et al.
year: 2021
url: https://arxiv.org/abs/2103.00020
teaches: embed.multi
minutes: 45
hook: A classifier can only say the thousand words it was trained on. This paper trains on 400 million captions, and then you write the classes yourself.

--- predict
q: First pass. CLIP reaches the accuracy of a ResNet-50 on ImageNet without seeing one labelled ImageNet image. Yet this is not the most important result. Which would you have not predicted?
- [ ] It needs a large batch :: Expected: the batch supplies the wrong answers. | concept
- [x] On changed versions of the images, such as sketches and unusual poses, it loses far less accuracy :: At **equal** ImageNet accuracy it is much more robust. That suggests that part of the normal score comes from peculiarities of ImageNet.
- [ ] The text encoder is a transformer :: A sensible choice, and not a surprise. | concept

--- text
**Contribution in one line.** Learn image and text encoders by asking which caption belongs to which image, at the scale of the web.

**Known before:** the same contrastive loss, on small datasets, and with images only.

**New here:** the scale, and the insight that the text encoder can **write the classifier** for any task afterwards.

--- text
The paper gives its method as a few lines of pseudocode. With axes, for features $I$ and $T$ of shape $(\ax{B}, \ax{C})$, both normalised:

$$S = e^{s}\, I\,T^{\top} \in \mathbb{R}^{\ax{B}\times \ax{B}}$$

The loss is the mean of the cross-entropy over rows and over columns, with the diagonal as target. $s$ is learned and starts at $\log(1/0.07)$.

--- number
q: By which factor are the cosines multiplied at the start of training?
answer: 14.29
tol: 0.1
why: $e^{\log(1/0.07)} = 1/0.07 = 14.3$. During training it grows, and the paper caps it at 100.

--- problem clip-loss

--- problem zero-shot-head

--- text
**Reproduce the core idea in miniature.** The strong claim is that language gives **combinations** for free. So build a world with two attributes: digits that are bright or dark, with captions such as "a dark seven digit". During training you never show a *bright seven*. Then ask the model to find it among 20 sentences.

Two ablations: a small batch, and a scale fixed at 1.

--- code title="The class that was never shown"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); xt, yt = lab.digits('test')
names = 'zero one two three four five six seven eight nine'.split()
vocab = {w: i for i, w in enumerate(names + 'a dark bright digit'.split())}

def scene(x, y, bright):                                      # an image and its caption
    img = x * (0.45 + 0.55 * bright.float()).view(-1, 1, 1, 1)
    words = [['a', 'bright' if b else 'dark', names[c], 'digit'] for c, b in zip(y.tolist(), bright.tolist())]
    return img, torch.tensor([[vocab[w] for w in s] for s in words])

def train(batch, learn_scale, seed, steps=300):
    torch.manual_seed(seed)
    image = nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32))
    text = nn.EmbeddingBag(len(vocab), 32)
    s = torch.tensor(2.6 if learn_scale else 0., requires_grad=learn_scale)
    opt = torch.optim.Adam([*image.parameters(), *text.parameters()] + ([s] if learn_scale else []), lr=5e-3)
    for _ in range(steps):
        j = torch.randint(0, 1500, (batch,))
        bright = torch.rand(batch) < .5
        bright = torch.where(y[j] == 7, torch.zeros_like(bright), bright)     # never show a bright seven
        img, cap = scene(x[j], y[j], bright)
        t = s.exp() * F.normalize(image(img), dim=1) @ F.normalize(text(cap), dim=1).T
        loss = (F.cross_entropy(t, torch.arange(batch)) + F.cross_entropy(t.T, torch.arange(batch))) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        _, caps = scene(xt[:20], torch.arange(20) % 10, torch.arange(20) >= 10)     # 20 sentences: dark 0-9, bright 0-9
        W = F.normalize(text(caps), dim=1)
        def acc(keep, bright):
            img, _ = scene(xt[keep], yt[keep], torch.full((int(keep.sum()),), bright))
            return ((F.normalize(image(img), dim=1) @ W.T).argmax(1) == yt[keep] + 10 * bright).float().mean().item()
        return acc(yt != 7, True), acc(yt == 7, True), s.exp().item()
print('batch  scale          seen pairs   "bright seven", never seen')
for batch, learn in ((64, True), (8, True), (64, False)):
    runs = torch.tensor([train(batch, learn, seed) for seed in range(3)])
    a, b, s = runs.mean(0).tolist()
    print(f'{batch:>4}   {s:>5.1f} {"learned" if learn else "fixed":<8}{a:>9.2f} {b:>14.2f} +- {runs[:, 1].std():.2f}')

--- reflect
q: All three settings are similar on seen pairs. What do the ablations do to the unseen pair, and what does it teach about reading results?
model: On seen pairs all three reach around 0.9. On the combination that never occurred, the full method stays there, while the small batch and the fixed scale fall to roughly half, with a larger spread between seeds. A small batch rarely contains a hard wrong answer, such as the dark seven next to a bright one. A scale of 1 makes the softmax so flat that directions are never sharply separated. If I had only measured on familiar data, I would have concluded that neither detail matters.

--- predict
q: You use a trained CLIP on satellite images with the classes "forest", "river" and "industrial". Accuracy is poor. What do you try first?
- [ ] Collect labels and train a new model :: Perhaps later. There is an attempt that costs five minutes. | concept
- [x] Write better sentences, such as "a satellite photo of a forest" :: The model has seen sentences and rarely single words. In the paper, prompt templates and averaging over many of them gained about five points on ImageNet.
- [ ] Raise the scale of the logits :: It sharpens the probabilities and cannot change which class is on top. | math

--- predict
q: Your reproduction trains well, but the loss never falls below 1.9 with 64 pairs of digits. What does it tell you?
- [ ] The learning rate is too large :: Then the loss would jump, and not stop at the same value every time. | concept
- [x] Several captions in a batch are correct for the same image :: Ten digits and 64 images: about six images share a caption. The loss calls five right answers wrong. Compute the floor: $\log 6.4 \approx 1.9$. Real data has the same problem on a smaller scale.
- [ ] The encoders are too small :: First ask what the best possible loss is. | concept

--- reflect
q: Name two limits of the method, and one idea to test.
model: Matching whole sentences rewards knowing **what** is in the picture and hardly **where** or **how many**, so CLIP is weak at counting and at relations such as "left of". And the captions of the web carry its prejudices along. A test in the small world: put two digits next to each other and use captions like "three left of five". Add as a hard wrong answer for each image the caption with the two numbers swapped, and measure how much that improves the order.
