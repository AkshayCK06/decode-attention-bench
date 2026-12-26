# How it works, from zero

No background in language models or performance work is needed. Each step builds on the last.

## 1. What is attention for?

A language model writes one **token** (a word or part of a word) at a time. Take:

> The cat sat on the mat because **it** was tired

To continue, the model must work out that "it" means the cat. Attention is how it looks back.
Each token is turned into lists of numbers:

- **Query (q):** what the current token is looking for
- **Key (k):** what an earlier token offers
- **Value (v):** the information that earlier token hands over if it is chosen

Keys and values of earlier tokens are saved so they need not be computed again. That store is
the **KV cache**. Producing one new token with it is called a **decode step**.

## 2. The three calculations

### Scores: how well does each key match?

Multiply matching positions and add them up (a **dot product**), then divide by √d, where `d`
is how many numbers each key has.

```
q     = [1, 0, 2, 1]        d = 4, so √d = 2
key 1 = [2, 5, 1, 0]   →   2 + 0 + 2 + 0 = 4   →   4 / 2 = 2
key 2 = [0, 3, 1, 4]   →   0 + 0 + 2 + 4 = 6   →   6 / 2 = 3
```

Dividing by √d stops the scores growing just because the lists are longer.

### Softmax: turn scores into shares

Raise e to each score, then divide by the total. Scores 2 and 3 become 0.27 and 0.73. The
shares are always positive and add up to 1, so token 2 gets 73% of the attention.

The code subtracts the largest score first. The shares stay the same, because every term is
divided by the same number, but it prevents overflow: e^1000 is too big to store.

### Weighted sum: collect the information

Multiply each value by its share and add them up. That is the output.

In NumPy the whole step is:

```python
scores = K @ q / sqrt(d)
p = softmax(scores)
out = p @ V
```

Real models do this several times side by side. Each copy is called a **head**.

## 3. How much work is that?

With `L` earlier tokens, K and V each hold `L × d` numbers, and every one must be read.

- **Data read:** `2 × L × d` numbers per head, at 4 bytes each
- **Arithmetic:** one multiply and one add per number, so `4 × L × d` operations per head

Divide them and you get about **0.5 operations per byte**, whatever the context length. This is
the **arithmetic intensity**, and it is very low. The computer fetches a lot of data and does
little with each piece.

## 4. Two limits: the roofline model

A processor can be held back by how fast it calculates, or by how fast memory delivers data.
Think of a kitchen: a fast cook still waits if ingredients arrive slowly.

This project measured both on an Apple M4, using one core:

- Memory delivers about 70 GB/s. At 0.5 operations per byte that allows 35 billion operations per second.
- The core's SIMD units can do about 127 billion operations per second.

35 is much lower than 127, so memory is the limit. The roofline plot draws this: a slope where
memory is the limit, and a flat roof where arithmetic is. Decode attention sits on the slope.

## 5. Caches, and why 2,048 tokens is special

A **cache** is small, fast memory next to the processor. The M4's performance cores share 16 MB
of it, called L2. With 8 heads and d = 128, each token takes:

```
2 (K and V) × 8 heads × 128 numbers × 4 bytes = 8,192 bytes
16 MB / 8,192 bytes = 2,048 tokens
```

So up to about 2,048 tokens the KV cache fits in L2. Beyond that, data must come from slower
main memory. The 8-thread measurements peak at exactly that size and then fall.

## 6. Why the same C code runs at three speeds

A modern core can work on 4 numbers with one instruction. This is **SIMD**.

| Flags | What the compiler does |
|---|---|
| `-O0` | Translates line by line, one number at a time |
| `-O3` | Multiplies 4 at a time, but still adds one by one, in order |
| `-O3 -ffast-math` | Multiplies and adds 4 at a time |

Why does `-O3` hold back? Computers round after every addition, so `(a + b) + c` can differ
slightly from `a + (b + c)`. The compiler will not change your result without permission.
`-ffast-math` gives that permission. The tests check that the results still match NumPy closely.

## 7. How to measure fairly

- **Test correctness first.** A fast wrong answer is worthless.
- **Warm up.** The first runs are slower, so they are thrown away.
- **Use the median.** One interruption from another program barely affects it.
- **Compare like with like.** NumPy is asked to use one thread, like the single-core C versions.
- **Use a big enough array to measure memory.** A small one would only measure the cache.

## 8. Why this matters

Long contexts make every token slower, because the whole KV cache is read each time. Faster
arithmetic alone does not help. What helps is moving fewer bytes (smaller number formats),
reusing each byte more (batching), or having faster memory. That is a large part of why
specialised hardware for language models puts so much effort into memory.
