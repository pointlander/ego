// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"math/rand"
	"runtime"
	"slices"
	"sync"
)

// rowIDScale keeps a row's identity on the same scale as the initial weights,
// so the parameter values in that row stay visible.
const rowIDScale = 0.02

// vecWidth is the width of each word vector.
const vecWidth = 128

// lmConfig is a pre-norm causal transformer.
// Each block is layer norm, causal self-attention, a residual, layer norm,
// a feed-forward layer, and a residual. A final layer norm and a map back
// to the word-vector width follow the stack.
type lmConfig struct {
	words, ctx, d, heads, dff, layers int
}

// shakespeareConfig is the model trained on pg100.txt and the first books
// in txt-files.tar.zip. Width 128 and context 128 leave room for that
// corpus. Each head is 16 floats wide, and the feed-forward layer is four
// times the width.
func shakespeareConfig(words int) lmConfig {
	return lmConfig{words: words, ctx: 128, d: vecWidth, heads: 8, dff: 512, layers: 2}
}

// lm is a word-vector transformer that reconstructs its own weights.
// Word vectors and slices of the parameter vector share one path: d floats
// in, the causal stack, d floats out. The training model uses width 128.
// The language loss scores the next word by a dot product plus a learned bias.
// There is no vocabulary-sized matrix. Word vectors and biases stay outside
// the reconstructed parameter vector. Word vectors train with the language
// loss and stay on the unit sphere. The bias does not.
type lm struct {
	words, ctx, d, heads, dff int
	p, g                      []float32
	vecs, gVec                []float32
	bias, gBias               []float32
	layers                    []block

	lnfw, lnfb int
	out        int
}

type block struct {
	ln1w, ln1b     int
	wq, wk, wv, wo int
	bq, bk, bv, bo int
	rel            int
	ln2w, ln2b     int
	w1, b1, w2, b2 int
}

func newLM(cfg lmConfig, vecs []float32, rng *rand.Rand) *lm {
	if cfg.words < 1 || cfg.ctx < 1 || cfg.d < 1 || cfg.heads < 1 || cfg.d%cfg.heads != 0 || cfg.dff < 1 || cfg.layers < 1 {
		panic("lm config")
	}
	if len(vecs) != cfg.words*cfg.d {
		panic("word vectors")
	}
	d, ctx, dff := cfg.d, cfg.ctx, cfg.dff
	n := lmParams(cfg)
	m := &lm{
		words: cfg.words, ctx: ctx, d: d, heads: cfg.heads, dff: dff,
		p:     make([]float32, n),
		g:     make([]float32, n),
		vecs:  vecs,
		gVec:  make([]float32, len(vecs)),
		bias:  make([]float32, cfg.words),
		gBias: make([]float32, cfg.words),
	}
	o := 0
	take := func(size int) int {
		at := o
		o += size
		return at
	}
	m.layers = make([]block, cfg.layers)
	for i := range m.layers {
		m.layers[i] = block{
			ln1w: take(d), ln1b: take(d),
			wq: take(d * d), wk: take(d * d), wv: take(d * d), wo: take(d * d),
			bq: take(d), bk: take(d), bv: take(d), bo: take(d),
			rel:  take(cfg.heads * ctx),
			ln2w: take(d), ln2b: take(d),
			w1: take(d * dff), b1: take(dff),
			w2: take(dff * d), b2: take(d),
		}
	}
	m.lnfw = take(d)
	m.lnfb = take(d)
	m.out = take(d * d)
	if o != n {
		panic("lm parameter layout does not match the count")
	}
	const std = 0.02
	initLM(rng, m.p[m.out:m.out+d*d], std)
	for _, layer := range m.layers {
		initLM(rng, m.p[layer.wq:layer.wq+d*d], std)
		initLM(rng, m.p[layer.wk:layer.wk+d*d], std)
		initLM(rng, m.p[layer.wv:layer.wv+d*d], std)
		initLM(rng, m.p[layer.wo:layer.wo+d*d], std)
		initLM(rng, m.p[layer.w1:layer.w1+d*dff], std)
		initLM(rng, m.p[layer.w2:layer.w2+dff*d], std)
		for _, off := range []int{layer.ln1w, layer.ln2w} {
			for j := 0; j < d; j++ {
				m.p[off+j] = 1
			}
		}
	}
	for j := 0; j < d; j++ {
		m.p[m.lnfw+j] = 1
	}
	return m
}

func lmParams(cfg lmConfig) int {
	d, ctx, dff := cfg.d, cfg.ctx, cfg.dff
	// Each layer adds a relative-position bias of heads*ctx.
	per := 2*d + 4*d*d + 4*d + cfg.heads*ctx + 2*d + d*dff + dff + dff*d + d
	return cfg.layers*per + 2*d + d*d
}

func initLM(rng *rand.Rand, w []float32, std float32) {
	for i := range w {
		w[i] = float32(rng.NormFloat64()) * std
	}
}

func (m *lm) w(off, n int) []float32  { return m.p[off : off+n] }
func (m *lm) dw(off, n int) []float32 { return m.g[off : off+n] }

type example struct {
	in, tgt []int
}

type blockTape struct {
	ln1, ln2 lnTape
	mha      mhaTape
	ffn      ffnTape
	r1       []float32
}

type lmTape struct {
	ids    []int
	blocks []blockTape
	lnf    lnTape
	pred   []float32
}

// forward runs one window of word ids through the shared vector path.
// len(ids) is at most the context length.
func (m *lm) forward(ids []int) lmTape {
	t := len(ids)
	if t == 0 || t > m.ctx {
		panic("context length")
	}
	d := m.d
	x := make([]float32, t*d)
	for i, id := range ids {
		if id < 0 || id >= m.words {
			panic("token id")
		}
		copy(x[i*d:(i+1)*d], m.vecs[id*d:(id+1)*d])
	}
	return m.forwardX(x, ids)
}

// forwardX is the shared data path. x is t vectors of width d, with
// t at most the context length. Relative position is added inside
// attention, so a token keeps the same neighbors when a window slides.
// The output has the same shape as x. ids is kept for the language-model
// backward; weight reconstruction passes nil.
func (m *lm) forwardX(x []float32, ids []int) lmTape {
	d := m.d
	if d < 1 || len(x)%d != 0 {
		panic("vector width")
	}
	t := len(x) / d
	if t == 0 || t > m.ctx {
		panic("context length")
	}
	if ids != nil && len(ids) != t {
		panic("id length")
	}
	h := make([]float32, len(x))
	copy(h, x)
	blocks := make([]blockTape, len(m.layers))
	for li, layer := range m.layers {
		n1 := lnForward(h, m.w(layer.ln1w, d), m.w(layer.ln1b, d), t, d)
		ay, attn := mhaForward(n1.y,
			m.w(layer.wq, d*d), m.w(layer.wk, d*d), m.w(layer.wv, d*d), m.w(layer.wo, d*d),
			m.w(layer.bq, d), m.w(layer.bk, d), m.w(layer.bv, d), m.w(layer.bo, d),
			m.w(layer.rel, m.heads*m.ctx),
			t, d, m.heads)
		r1 := addVec(h, ay)
		n2 := lnForward(r1, m.w(layer.ln2w, d), m.w(layer.ln2b, d), t, d)
		fy, ffn := ffnForward(n2.y, m.w(layer.w1, d*m.dff), m.w(layer.w2, m.dff*d), m.w(layer.b1, m.dff), m.w(layer.b2, d), t, d, m.dff)
		h = addVec(r1, fy)
		blocks[li] = blockTape{ln1: n1, ln2: n2, mha: attn, ffn: ffn, r1: r1}
	}
	nf := lnForward(h, m.w(m.lnfw, d), m.w(m.lnfb, d), t, d)
	pred := mul(nf.y, m.w(m.out, d*d), t, d, d)
	return lmTape{ids: append([]int(nil), ids...), blocks: blocks, lnf: nf, pred: pred}
}

// backward accumulates the gradient of the mean next-word loss.
// Each position scores the target word and either every word or nNeg other
// words. nNeg <= 0 scores the whole lexicon. ns, when set, draws those other
// words with probability proportional to count^0.75. inv is 1 over the batch
// tokens. The returned value is the sum of token losses. Word-vector and
// bias gradients accumulate into m.gVec and m.gBias, which this function
// does not clear.
func (m *lm) backward(tp lmTape, tgt []int, inv float32, rng *rand.Rand, nNeg int, ns *noise) float32 {
	t, d := len(tp.ids), m.d
	if len(tgt) != t {
		panic("target length")
	}
	scale := fsqrt(float32(d))
	dPred := make([]float32, t*d)
	var nll float32
	for i := 0; i < t; i++ {
		pred := tp.pred[i*d : (i+1)*d]
		classes := m.classes(tgt[i], rng, nNeg, ns)
		nll += m.scoreGrad(pred, dPred[i*d:(i+1)*d], tgt[i], classes, scale, inv)
	}

	dH := m.backwardPred(tp, dPred)
	for i := 0; i < t; i++ {
		id := tp.ids[i]
		axpy(1, dH[i*d:(i+1)*d], m.gVec[id*d:(id+1)*d])
	}
	return nll
}

// backwardPred backpropagates a gradient on the output vectors through the
// shared stack. The result is the gradient at the input vectors.
func (m *lm) backwardPred(tp lmTape, dPred []float32) []float32 {
	d := m.d
	if len(dPred) == 0 || len(dPred)%d != 0 || len(dPred) != len(tp.pred) {
		panic("pred gradient")
	}
	t := len(dPred) / d
	dNf := make([]float32, t*d)
	mulBackward(tp.lnf.y, m.w(m.out, d*d), dPred, t, d, d, dNf, m.dw(m.out, d*d))
	dH := lnBackward(tp.lnf, m.w(m.lnfw, d), m.dw(m.lnfw, d), m.dw(m.lnfb, d), dNf)
	for li := len(m.layers) - 1; li >= 0; li-- {
		dH = m.backwardBlock(m.layers[li], tp.blocks[li], dH)
	}
	return dH
}

// reconstruct runs the parameter vector through the same path as word vectors.
// The vector is cut into rows of width d. Each row is added to a unit vector
// of its index, scaled by rowIDScale, so a shuffled window still names the
// parameter it is copying. order is a permutation of those rows; a nil order
// keeps index order. The target is detached. Its gradient is not taken.
// Input gradients are added into m.g because the input contains the parameter
// vector. m.g is not cleared. The mean squared error and the relative error
// are unscaled.
func (m *lm) reconstruct(target []float32, order []int) (mse, rel float32) {
	if len(target) != len(m.p) || len(m.p) == 0 {
		panic("reconstruct target")
	}
	d := m.d
	n := len(m.p)
	nTok := (n + d - 1) / d
	if order == nil {
		order = make([]int, nTok)
		for i := range order {
			order[i] = i
		}
	} else if len(order) != nTok {
		panic("row order")
	}
	for _, tok := range order {
		if tok < 0 || tok >= nTok {
			panic("row order")
		}
	}
	type span struct{ at, n int }
	var spans []span
	for at := 0; at < nTok; {
		nwin := m.ctx
		if at+nwin > nTok {
			nwin = nTok - at
		}
		spans = append(spans, span{at, nwin})
		at += nwin
	}
	inv := 2 / float32(n)
	run := func(at, nwin int, gAE []float32) (sse, energy float32) {
		wm := *m
		wm.g = gAE
		x := make([]float32, nwin*d)
		id := make([]float32, d)
		src := make([]int, nwin)
		raw := make([]int, nwin)
		for ti := 0; ti < nwin; ti++ {
			begin := order[at+ti] * d
			end := begin + d
			if end > n {
				end = n
			}
			src[ti] = begin
			raw[ti] = end - begin
			copy(x[ti*d:ti*d+raw[ti]], m.p[begin:end])
			rowIdentity(id, order[at+ti])
			axpy(rowIDScale, id[:raw[ti]], x[ti*d:ti*d+raw[ti]])
		}
		tp := wm.forwardX(x, nil)
		dPred := make([]float32, len(x))
		for ti := 0; ti < nwin; ti++ {
			base := ti * d
			for j := 0; j < raw[ti]; j++ {
				idx := src[ti] + j
				diff := tp.pred[base+j] - target[idx]
				sse += diff * diff
				energy += target[idx] * target[idx]
				dPred[base+j] = diff * inv
			}
		}
		dH := wm.backwardPred(tp, dPred)
		for ti := 0; ti < nwin; ti++ {
			base := ti * d
			axpy(1, dH[base:base+raw[ti]], gAE[src[ti]:src[ti]+raw[ti]])
		}
		return sse, energy
	}
	var sse, energy float32
	if len(spans) == 1 {
		sse, energy = run(spans[0].at, spans[0].n, m.g)
	} else {
		nwork := runtime.GOMAXPROCS(0)
		if nwork > len(spans) {
			nwork = len(spans)
		}
		partialG := make([][]float32, nwork)
		partialSSE := make([]float32, nwork)
		partialE := make([]float32, nwork)
		var wg sync.WaitGroup
		wg.Add(nwork)
		for w := 0; w < nwork; w++ {
			go func(w int) {
				defer wg.Done()
				gAE := make([]float32, len(m.g))
				var ps, pe float32
				for i := w; i < len(spans); i += nwork {
					s, e := run(spans[i].at, spans[i].n, gAE)
					ps += s
					pe += e
				}
				partialG[w] = gAE
				partialSSE[w] = ps
				partialE[w] = pe
			}(w)
		}
		wg.Wait()
		for w := 0; w < nwork; w++ {
			sse += partialSSE[w]
			energy += partialE[w]
			for i, v := range partialG[w] {
				m.g[i] += v
			}
		}
	}
	mse = sse / float32(n)
	if energy == 0 {
		return mse, 0
	}
	rel = fsqrt(sse / energy)
	return mse, rel
}

// classes is the target followed by other word ids. nNeg <= 0, or a request
// for every other word, returns the whole lexicon. A nil noise table draws
// the others uniformly. Otherwise they are drawn from that table.
func (m *lm) classes(tgt int, rng *rand.Rand, nNeg int, ns *noise) []int {
	if tgt < 0 || tgt >= m.words {
		panic("token id")
	}
	if nNeg <= 0 || nNeg >= m.words-1 {
		ids := make([]int, m.words)
		for i := range ids {
			ids[i] = i
		}
		return ids
	}
	if rng == nil {
		panic("missing rng")
	}
	ids := make([]int, 1, nNeg+1)
	ids[0] = tgt
	tries := 0
	limit := nNeg * 4
	if limit < 16 {
		limit = 16
	}
	for len(ids) < nNeg+1 && tries < limit {
		tries++
		var id int
		if ns == nil {
			id = rng.Intn(m.words)
		} else {
			id = ns.draw(rng)
		}
		dup := false
		for _, have := range ids {
			if have == id {
				dup = true
				break
			}
		}
		if !dup {
			ids = append(ids, id)
		}
	}
	return ids
}

// scoreGrad writes the gradient of one token's log loss. classes contains tgt.
func (m *lm) scoreGrad(pred, dPred []float32, tgt int, classes []int, scale, inv float32) float32 {
	d := m.d
	scores := make([]float32, len(classes))
	max := finf()
	tIndex := -1
	for k, id := range classes {
		if id == tgt {
			tIndex = k
		}
		base := id * d
		s := dot32(pred, m.vecs[base:base+d])*scale + m.bias[id]
		scores[k] = s
		if s > max {
			max = s
		}
	}
	if tIndex < 0 {
		panic("target not scored")
	}
	tgtScore := scores[tIndex]
	var sum float32
	for k, s := range scores {
		e := fexp(s - max)
		scores[k] = e
		sum += e
	}
	invSum := 1 / sum
	for k, id := range classes {
		db := scores[k] * invSum
		if k == tIndex {
			db -= 1
		}
		db *= inv
		m.gBias[id] += db
		ds := db * scale
		base := id * d
		axpy(ds, m.vecs[base:base+d], dPred)
		axpy(ds, pred, m.gVec[base:base+d])
	}
	return max + flog(sum) - tgtScore
}

// normalizeVecs puts every word vector back on the unit sphere.
func (m *lm) normalizeVecs() {
	d := m.d
	for i := 0; i < m.words; i++ {
		row := m.vecs[i*d : (i+1)*d]
		sum := sumsq(row)
		if sum == 0 {
			continue
		}
		scale(1/fsqrt(sum), row)
	}
}

func (m *lm) backwardBlock(layer block, tp blockTape, dH []float32) []float32 {
	d := m.d
	dN2 := ffnBackward(tp.ffn,
		m.w(layer.w1, d*m.dff), m.w(layer.w2, m.dff*d),
		m.dw(layer.w1, d*m.dff), m.dw(layer.w2, m.dff*d),
		m.dw(layer.b1, m.dff), m.dw(layer.b2, d), dH)
	dR1Skip := lnBackward(tp.ln2, m.w(layer.ln2w, d), m.dw(layer.ln2w, d), m.dw(layer.ln2b, d), dN2)
	dR1 := make([]float32, len(dH))
	for i := range dR1 {
		dR1[i] = dH[i] + dR1Skip[i]
	}
	dN1 := mhaBackward(tp.mha,
		m.w(layer.wq, d*d), m.w(layer.wk, d*d), m.w(layer.wv, d*d), m.w(layer.wo, d*d),
		m.dw(layer.wq, d*d), m.dw(layer.wk, d*d), m.dw(layer.wv, d*d), m.dw(layer.wo, d*d),
		m.dw(layer.bq, d), m.dw(layer.bk, d), m.dw(layer.bv, d), m.dw(layer.bo, d),
		m.dw(layer.rel, m.heads*m.ctx), dR1)
	dIn := lnBackward(tp.ln1, m.w(layer.ln1w, d), m.dw(layer.ln1w, d), m.dw(layer.ln1b, d), dN1)
	for i := range dIn {
		dIn[i] += dR1[i]
	}
	return dIn
}

// nll is the mean next-word loss. nNeg <= 0 scores every word vector.
// Transformer gradients accumulate into m.g. Word-vector and bias gradients
// replace m.gVec and m.gBias.
func (m *lm) nll(batch []example, rng *rand.Rand, nNeg int, ns *noise) float32 {
	for i := range m.gVec {
		m.gVec[i] = 0
	}
	for i := range m.gBias {
		m.gBias[i] = 0
	}
	n := 0
	for _, ex := range batch {
		n += len(ex.in)
	}
	if n == 0 {
		return 0
	}
	inv := 1 / float32(n)
	var sum float32
	for _, ex := range batch {
		tp := m.forward(ex.in)
		sum += m.backward(tp, ex.tgt, inv, rng, nNeg, ns)
	}
	return sum / float32(n)
}

// initBias sets each bias to the smoothed log frequency of that word.
func (m *lm) initBias(counts []int) {
	if len(counts) != m.words {
		panic("bias counts")
	}
	sum := float64(m.words)
	for _, c := range counts {
		if c > 0 {
			sum += float64(c)
		}
	}
	for i, c := range counts {
		n := 1.0
		if c > 0 {
			n += float64(c)
		}
		m.bias[i] = float32(math.Log(n / sum))
	}
}

// sample continues prompt by n tokens. Each step predicts a vector and
// picks a word near it. temp scales the similarities. topK keeps only the
// nearest words; zero or a topK at least as wide as the lexicon keeps every word.
func (m *lm) sample(rng *rand.Rand, prompt []int, n int, temp float32, topK int) []int {
	ids, _ := m.sampleScored(rng, prompt, n, temp, topK)
	return ids
}

// sampleScored is sample plus the log probability of the tokens it adds.
// The prompt tokens are not part of the score.
func (m *lm) sampleScored(rng *rand.Rand, prompt []int, n int, temp float32, topK int) ([]int, float32) {
	if temp <= 0 {
		temp = 1
	}
	ids := append([]int(nil), prompt...)
	if len(ids) == 0 {
		ids = []int{0}
	}
	scores := make([]float32, m.words)
	var logp float32
	for range n {
		window := ids
		if len(window) > m.ctx {
			window = window[len(window)-m.ctx:]
		}
		tp := m.forward(window)
		pred := tp.pred[(len(window)-1)*m.d : len(window)*m.d]
		scale := fsqrt(float32(m.d))
		for i := 0; i < m.words; i++ {
			base := i * m.d
			scores[i] = dot32(pred, m.vecs[base:base+m.d])*scale + m.bias[i]
		}
		id, lp := sampleRow(rng, scores, temp, topK)
		ids = append(ids, id)
		logp += lp
	}
	return ids, logp
}

// sampleBest draws rollouts and keeps the continuation with the highest
// probability. The score is the sum of the log probabilities of the new tokens.
func (m *lm) sampleBest(rng *rand.Rand, prompt []int, n, rollouts int, temp float32, topK int) []int {
	if rollouts < 1 {
		rollouts = 1
	}
	var best []int
	bestLog := finf()
	for range rollouts {
		ids, logp := m.sampleScored(rng, prompt, n, temp, topK)
		if best == nil || logp > bestLog {
			best = ids
			bestLog = logp
		}
	}
	return best
}

func sampleRow(rng *rand.Rand, logits []float32, temp float32, topK int) (int, float32) {
	row := make([]float32, len(logits))
	for i, v := range logits {
		row[i] = v / temp
	}
	if topK > 0 && topK < len(row) {
		order := append([]float32(nil), row...)
		slices.Sort(order)
		thresh := order[len(order)-topK]
		for i, v := range row {
			if v < thresh {
				row[i] = finf()
			}
		}
	}
	max := finf()
	for _, v := range row {
		if v > max {
			max = v
		}
	}
	var sum float32
	probs := make([]float32, len(row))
	for i, v := range row {
		if fisNegInf(v) {
			continue
		}
		probs[i] = fexp(v - max)
		sum += probs[i]
	}
	logp := func(i int) float32 {
		if sum == 0 || probs[i] == 0 {
			return finf()
		}
		return flog(probs[i]) - flog(sum)
	}
	r := float32(rng.Float64()) * sum
	var acc float32
	for i, p := range probs {
		acc += p
		if r <= acc {
			return i, logp(i)
		}
	}
	return len(row) - 1, logp(len(row) - 1)
}

func addBias(y, b []float32, t, d int) {
	for i := 0; i < t; i++ {
		axpy(1, b, y[i*d:(i+1)*d])
	}
}

func accBias(g, dy []float32, t, d int) {
	for i := 0; i < t; i++ {
		axpy(1, dy[i*d:(i+1)*d], g)
	}
}

const lnEps = 1e-5

type lnTape struct {
	y, xhat    []float32
	mean, rstd []float32
	t, d       int
}

func lnForward(x, w, b []float32, t, d int) lnTape {
	xhat := make([]float32, t*d)
	mean := make([]float32, t)
	rstd := make([]float32, t)
	y := make([]float32, t*d)
	invD := 1 / float32(d)
	for i := 0; i < t; i++ {
		var sum float32
		for j := 0; j < d; j++ {
			sum += x[i*d+j]
		}
		mu := sum * invD
		var varr float32
		for j := 0; j < d; j++ {
			dl := x[i*d+j] - mu
			varr += dl * dl
		}
		varr *= invD
		rs := 1 / fsqrt(varr+lnEps)
		mean[i] = mu
		rstd[i] = rs
		for j := 0; j < d; j++ {
			xh := (x[i*d+j] - mu) * rs
			xhat[i*d+j] = xh
			y[i*d+j] = xh*w[j] + b[j]
		}
	}
	return lnTape{y: y, xhat: xhat, mean: mean, rstd: rstd, t: t, d: d}
}

func lnBackward(tp lnTape, w, gw, gb, dy []float32) []float32 {
	t, d := tp.t, tp.d
	dx := make([]float32, t*d)
	invD := 1 / float32(d)
	for i := 0; i < t; i++ {
		rs := tp.rstd[i]
		var sumDy, sumDyXhat float32
		for j := 0; j < d; j++ {
			dxh := dy[i*d+j] * w[j]
			dx[i*d+j] = dxh
			sumDy += dxh
			sumDyXhat += dxh * tp.xhat[i*d+j]
			gw[j] += dy[i*d+j] * tp.xhat[i*d+j]
			gb[j] += dy[i*d+j]
		}
		sumDy *= invD
		sumDyXhat *= invD
		for j := 0; j < d; j++ {
			dx[i*d+j] = rs * (dx[i*d+j] - sumDy - tp.xhat[i*d+j]*sumDyXhat)
		}
	}
	return dx
}

type mhaTape struct {
	x, q, k, v  []float32
	attn, ctx   []float32
	t, d, h, dh int
}

func mhaForward(x, wq, wk, wv, wo, bq, bk, bv, bo, rel []float32, t, d, h int) ([]float32, mhaTape) {
	dh := d / h
	if h < 1 || len(rel)%h != 0 {
		panic("relative position")
	}
	span := len(rel) / h
	q := mul(x, wq, t, d, d)
	k := mul(x, wk, t, d, d)
	v := mul(x, wv, t, d, d)
	addBias(q, bq, t, d)
	addBias(k, bk, t, d)
	addBias(v, bv, t, d)
	scale := 1 / fsqrt(float32(dh))
	attn := make([]float32, h*t*t)
	ctx := make([]float32, t*d)
	scores := make([]float32, t)
	for head := 0; head < h; head++ {
		for i := 0; i < t; i++ {
			max := finf()
			for j := 0; j <= i; j++ {
				dist := i - j
				if dist >= span {
					panic("relative position")
				}
				qs := q[i*d+head*dh : i*d+head*dh+dh]
				ks := k[j*d+head*dh : j*d+head*dh+dh]
				s := dot32(qs, ks)*scale + rel[head*span+dist]
				scores[j] = s
				if s > max {
					max = s
				}
			}
			var sum float32
			base := (head*t + i) * t
			for j := 0; j <= i; j++ {
				e := fexp(scores[j] - max)
				attn[base+j] = e
				sum += e
			}
			inv := 1 / sum
			for j := 0; j <= i; j++ {
				attn[base+j] *= inv
			}
			row := ctx[i*d+head*dh : i*d+head*dh+dh]
			for j := 0; j <= i; j++ {
				axpy(attn[base+j], v[j*d+head*dh:j*d+head*dh+dh], row)
			}
		}
	}
	y := mul(ctx, wo, t, d, d)
	addBias(y, bo, t, d)
	return y, mhaTape{x: x, q: q, k: k, v: v, attn: attn, ctx: ctx, t: t, d: d, h: h, dh: dh}
}

func mhaBackward(tp mhaTape, wq, wk, wv, wo, gq, gk, gv, gwo, gbq, gbk, gbv, gbo, grel, dy []float32) []float32 {
	t, d, h, dh := tp.t, tp.d, tp.h, tp.dh
	dCtx := make([]float32, t*d)
	mulBackward(tp.ctx, wo, dy, t, d, d, dCtx, gwo)
	accBias(gbo, dy, t, d)

	dAttn := make([]float32, h*t*t)
	dV := make([]float32, t*d)
	for head := 0; head < h; head++ {
		for i := 0; i < t; i++ {
			base := (head*t + i) * t
			drow := dCtx[i*d+head*dh : i*d+head*dh+dh]
			for j := 0; j <= i; j++ {
				vrow := tp.v[j*d+head*dh : j*d+head*dh+dh]
				dAttn[base+j] = dot32(drow, vrow)
				axpy(tp.attn[base+j], drow, dV[j*d+head*dh:j*d+head*dh+dh])
			}
		}
	}

	scale := 1 / fsqrt(float32(dh))
	if h < 1 || len(grel)%h != 0 {
		panic("relative position")
	}
	span := len(grel) / h
	dQ := make([]float32, t*d)
	dK := make([]float32, t*d)
	for head := 0; head < h; head++ {
		for i := 0; i < t; i++ {
			base := (head*t + i) * t
			dot := dot32(tp.attn[base:base+i+1], dAttn[base:base+i+1])
			qrow := tp.q[i*d+head*dh : i*d+head*dh+dh]
			dq := dQ[i*d+head*dh : i*d+head*dh+dh]
			for j := 0; j <= i; j++ {
				dist := i - j
				if dist >= span {
					panic("relative position")
				}
				dScore := tp.attn[base+j] * (dAttn[base+j] - dot)
				dS := dScore * scale
				krow := tp.k[j*d+head*dh : j*d+head*dh+dh]
				axpy(dS, krow, dq)
				axpy(dS, qrow, dK[j*d+head*dh:j*d+head*dh+dh])
				grel[head*span+dist] += dScore
			}
		}
	}

	dx := make([]float32, t*d)
	mulBackward(tp.x, wq, dQ, t, d, d, dx, gq)
	mulBackward(tp.x, wk, dK, t, d, d, dx, gk)
	mulBackward(tp.x, wv, dV, t, d, d, dx, gv)
	accBias(gbq, dQ, t, d)
	accBias(gbk, dK, t, d)
	accBias(gbv, dV, t, d)
	return dx
}

type ffnTape struct {
	x, z, h   []float32
	t, d, dff int
}

func ffnForward(x, w1, w2, b1, b2 []float32, t, d, dff int) ([]float32, ffnTape) {
	z := mul(x, w1, t, d, dff)
	addBias(z, b1, t, dff)
	h := make([]float32, len(z))
	for i, v := range z {
		h[i] = gelu(v)
	}
	y := mul(h, w2, t, dff, d)
	addBias(y, b2, t, d)
	return y, ffnTape{x: x, z: z, h: h, t: t, d: d, dff: dff}
}

func ffnBackward(tp ffnTape, w1, w2, gw1, gw2, gb1, gb2, dy []float32) []float32 {
	dh := make([]float32, tp.t*tp.dff)
	mulBackward(tp.h, w2, dy, tp.t, tp.dff, tp.d, dh, gw2)
	accBias(gb2, dy, tp.t, tp.d)
	dz := make([]float32, len(dh))
	for i, v := range dh {
		dz[i] = v * geluPrime(tp.z[i])
	}
	dx := make([]float32, tp.t*tp.d)
	mulBackward(tp.x, w1, dz, tp.t, tp.d, tp.dff, dx, gw1)
	accBias(gb1, dz, tp.t, tp.dff)
	return dx
}
