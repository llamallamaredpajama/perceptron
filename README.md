# THE PERCEPTRON

An interactive exploration of Frank Rosenblatt's 1957 Perceptron -- the first machine that could learn. Built as a single HTML file with zero dependencies.

**[Live Demo](https://perceptron-demo.vercel.app)** (placeholder -- updated after deploy)

## What's Inside

Five scroll-driven sections with a retro CRT terminal aesthetic:

1. **Hero** -- Typewriter intro with animated title
2. **Historical Timeline** -- From 1943 McCulloch-Pitts neurons through the 1969 "AI Winter" and beyond
3. **Mark I Photocell Array** -- Draw on a 20x20 pixel grid, train the perceptron to classify patterns in real time
4. **Decision Boundary** -- Watch the perceptron learn (or fail to learn) a linear separator between two classes
5. **The XOR Limitation** -- Interactive proof of why a single perceptron can never solve XOR, and why that matters

## Run Locally

```
open perceptron.html
```

That's it. No build step, no server, no dependencies.

## Run Tests

```
node test-perceptron.mjs
```

34 tests covering the Perceptron class: prediction, training, convergence, and edge cases.

## Historical Context

Frank Rosenblatt built the Mark I Perceptron at the Cornell Aeronautical Laboratory in 1957. It used 400 photocells (a 20x20 grid) connected to "association units" with adjustable weights. The New York Times reported it as an "electronic brain" that could learn to recognize patterns.

In 1969, Minsky and Papert published *Perceptrons*, proving that a single-layer perceptron cannot learn non-linearly-separable functions like XOR. This contributed to the first "AI Winter." The limitation was eventually overcome by multi-layer networks (what we now call deep learning).

## Tech

- Single HTML file (1,887 lines)
- Vanilla JavaScript, CSS animations, Canvas API
- Zero external dependencies
- CRT phosphor aesthetic with amber/green color scheme
