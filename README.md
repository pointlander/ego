# Ego

Ego trains a word-vector transformer on Shakespeare's works. The same network reconstructs its own weights.

Tokens are 64 floats: a unit direction of 63 floats and one value channel. A word leaves the value channel at 0. Each parameter is its own token. Its direction is made the same way as a word vector, from the parameter index, and the value channel holds the parameter. A training window alternates word tokens and weight tokens and starts with a word. Both go through one causal stack: a position vector is added, then two pre-norm blocks, a final layer norm, and a map back to 64 floats. Each block is layer norm, causal self-attention, a residual, layer norm, a GELU feed-forward layer, and a residual. The Shakespeare configuration is context 64, width 64, 4 heads, feed-forward width 256, and 2 layers.

The language loss scores the next word in the text by a scaled dot product with that word's direction. Every distinct token has a vector. Those vectors stay outside the reconstructed parameter vector, train with the language loss, and are projected back onto the unit sphere in the first 63 coordinates. Reconstruction measures mean squared error on the value channel of the weight tokens in that same window, against a detached copy of the parameters.

Arithmetic is float32. Matrix products, dots, and Adam use the portable `simd` package.

`model.go` is a separate four-layer autoencoder. It narrows each token from 8 floats to 6 and reconstructs its own parameters. The training program does not call it.

## Build

Go 1.27 or later. Enable the `simd` experiment:

```
GOEXPERIMENT=simd go test ./...
GOEXPERIMENT=simd go run .
```

`go run` reads `pg100.txt` from the current directory. When the Project Gutenberg start and end markers are present, the header and footer are removed.

Tokens keep letters, digits, apostrophes, and hyphens together. Any other punctuation mark is its own token, and so is a newline. Other whitespace is dropped.

Training starts with 1200 reconstruction steps on mixed windows. The text is then read from the start for 3 epochs at batch 16 and learning rate `1e-3`. Each joint step applies the language loss and the reconstruction loss to the same window. The language loss draws 64 negative word vectors. Every third of the way, and at the end, the program prints 40 tokens sampled from “To be, or not to be, that is the” at temperature 0.8 with the top 40 words kept.

## License

BSD. See [LICENSE](LICENSE).
