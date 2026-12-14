# Ego

Ego trains a word-vector transformer on Shakespeare's works and the first 10 books in `txt-files.tar.zip`. The same network reconstructs its own weights.

Word vectors and rows of the parameter vector are sequences of 128 floats. Both go through one causal stack: two pre-norm blocks, a final layer norm, and a map back to 128 floats. Each block is layer norm, causal self-attention with a relative position bias, a residual, layer norm, a GELU feed-forward layer, and a residual. The training configuration is context 128, width 128, 8 heads, feed-forward width 512, and 2 layers.

The language loss scores the next word by a scaled dot product with that word's vector, plus a learned bias. Every distinct token has a vector. Those vectors start from character n-grams, so related spellings begin near each other. They stay outside the reconstructed parameter vector, train with the language loss, and are projected back onto the unit sphere. The bias stays outside that vector too. Reconstruction packs the parameter vector into rows of 128, adds a stable identity for each row index, shuffles the row order, and measures mean squared error against a detached copy of those parameters.

Arithmetic is float32. Matrix products, dots, and Adam use the portable `simd` package.

`model.go` is a separate four-layer autoencoder. It narrows each token from 8 floats to 6 and reconstructs its own parameters. The training program does not call it.

## Build

Go 1.27 or later. Enable the `simd` experiment:

```
GOEXPERIMENT=simd go test ./...
GOEXPERIMENT=simd go run .
GOEXPERIMENT=simd go run . -infer -prompt "To be, or not to be"
```

`go run` reads `pg100.txt` and the first 10 `.txt` members of `txt-files.tar` inside `txt-files.tar.zip`, in archive order. When the Project Gutenberg start and end markers are present, the header and footer are removed. Each book stays separate. The last 5% of each book is held out of training. At the end of training the program writes `ego.weights`, which holds the parameters, the trained word vectors, the biases, and the vocabulary.

`-infer` loads that file and continues `-prompt`. It draws 32 continuations of 40 tokens at temperature 0.8 with the top 40 words kept, and prints the continuation with the highest probability. The prompt is split with the same rules as training. A word that is not in the saved vocabulary is an error.

Tokens keep letters, digits, apostrophes, and hyphens together. Any other punctuation mark is its own token, and so is a newline. Other whitespace is dropped.

Training starts with 1200 reconstruction steps, then runs 8 epochs at batch 16. Windows are random spans inside one book. The learning rate starts at `1e-3` and falls to `1e-4`. Word vectors and biases use one tenth of that rate. The language loss draws 256 negative words with probability proportional to count to the power 0.75. Reconstruction runs on every step until its relative error is at most 0.05, and on every 8th step after that. Every third of the way, and at the end, the program prints the held-out loss and 40 tokens sampled from “To be, or not to be, that is the” at temperature 0.8 with the top 40 words kept. `-infer` uses that sampler for each rollout.

## License

BSD. See [LICENSE](LICENSE).
