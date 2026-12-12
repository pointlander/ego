// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math/rand"
	"slices"
	"strconv"
)

// vecWidth is the width of each word vector in the Shakespeare model.
const vecWidth = 64

// lmConfig is a pre-norm causal transformer.
// Each block is layer norm, causal self-attention, a residual, layer norm,
// a feed-forward layer, and a residual. A final layer norm and a map back
// to the word-vector width follow the stack.
type lmConfig struct {
	words, ctx, d, heads, dff, layers int
}

// shakespeareConfig is the model trained on pg100.txt.
// A token is 64 floats: a 63-float unit direction and one value channel.
func shakespeareConfig(words int) lmConfig {
	return lmConfig{words: words, ctx: 64, d: vecWidth, heads: 4, dff: 256, layers: 2}
}

// lm is a word-vector transformer that reconstructs its own weights.
// A token is d floats. The leading d-1 floats are a unit direction and the
// last float is a value channel. Words keep that channel at 0. Each parameter
// is one token: its direction is a word vector of the parameter index, and
// its value channel carries the parameter. Training windows alternate word
// tokens and weight tokens. The Shakespeare model uses width 64. The language
// loss scores the next word by a dot product. Word vectors stay outside the
// reconstructed parameter vector.
type lm struct {
	words, ctx, d, heads, dff int
	p, g                      []float32
	vecs, gVec                []float32
	code                      []float32
	layers                    []block

	pos        int
	lnfw, lnfb int
	out        int
}

type block struct {
	ln1w, ln1b     int
	wq, wk, wv, wo int
	bq, bk, bv, bo int
	ln2w, ln2b     int
	w1, b1, w2, b2 int
}

func newLM(cfg lmConfig, vecs []float32, rng *rand.Rand) *lm {
	if cfg.words < 1 || cfg.ctx < 1 || cfg.d < 2 || cfg.heads < 1 || cfg.d%cfg.heads != 0 || cfg.dff < 1 || cfg.layers < 1 {
		panic("lm config")
	}
	if len(vecs) != cfg.words*cfg.d {
		panic("word vectors")
	}
	d, ctx, dff := cfg.d, cfg.ctx, cfg.dff
	per := 2*d + 4*d*d + 4*d + 2*d + d*dff + dff + dff*d + d
	n := ctx*d + cfg.layers*per + 2*d + d*d
	m := &lm{
		words: cfg.words, ctx: ctx, d: d, heads: cfg.heads, dff: dff,
		p:    make([]float32, n),
		g:    make([]float32, n),
		vecs: vecs,
		gVec: make([]float32, len(vecs)),
	}
	o := 0
	take := func(size int) int {
		at := o
		o += size
		return at
	}
	m.pos = take(ctx * d)
	m.layers = make([]block, cfg.layers)
	for i := range m.layers {
		m.layers[i] = block{
			ln1w: take(d), ln1b: take(d),
			wq: take(d * d), wk: take(d * d), wv: take(d * d), wo: take(d * d),
			bq: take(d), bk: take(d), bv: take(d), bo: take(d),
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
	initLM(rng, m.p[m.pos:m.pos+ctx*d], std)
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

func initLM(rng *rand.Rand, w []float32, std float32) {
	for i := range w {
		w[i] = float32(rng.NormFloat64()) * std
	}
}

func (m *lm) w(off, n int) []float32  { return m.p[off : off+n] }
func (m *lm) dw(off, n int) []float32 { return m.g[off : off+n] }

type example struct {
	in, tgt []int
	// param[i] >= 0 is the parameter index carried by a weight token.
	// A negative entry, or a nil slice, means position i is a word.
	param []int
}

type blockTape struct {
	ln1, ln2 lnTape
	mha      mhaTape
	ffn      ffnTape
	r1       []float32
}

type lmTape struct {
	ids    []int
	param  []int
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

// forwardEx runs a window that may mix word tokens and weight tokens.
// Weight tokens use the parameter index in ex.param. Their value channel
// is the current parameter. Word tokens use ex.in.
func (m *lm) forwardEx(ex example) lmTape {
	if ex.param == nil {
		return m.forward(ex.in)
	}
	t := len(ex.in)
	if t == 0 || t > m.ctx || len(ex.param) != t || len(ex.tgt) != t {
		panic("example length")
	}
	d := m.d
	value := d - 1
	x := make([]float32, t*d)
	var code []float32
	for i := range ex.in {
		if ex.param[i] < 0 {
			id := ex.in[i]
			if id < 0 || id >= m.words {
				panic("token id")
			}
			copy(x[i*d:(i+1)*d], m.vecs[id*d:(id+1)*d])
			continue
		}
		pi := ex.param[i]
		if pi < 0 || pi >= len(m.p) {
			panic("parameter index")
		}
		if code == nil {
			code = m.codes()
		}
		token := x[i*d : (i+1)*d]
		copy(token, code[pi*d:(pi+1)*d])
		token[value] = m.p[pi]
	}
	tp := m.forwardX(x, nil)
	tp.ids = append([]int(nil), ex.in...)
	tp.param = append([]int(nil), ex.param...)
	return tp
}

// forwardX is the shared data path. x is t vectors of width d, with
// t at most the context length. Each vector is added to that step's
// position vector and run through the causal stack. The output has the
// same shape as x. ids is kept for the language-model backward; weight
// reconstruction passes nil.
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
	pos := m.w(m.pos, m.ctx*d)
	for i := 0; i < t; i++ {
		row := h[i*d : (i+1)*d]
		copy(row, x[i*d:(i+1)*d])
		axpy(1, pos[i*d:(i+1)*d], row)
	}
	blocks := make([]blockTape, len(m.layers))
	for li, layer := range m.layers {
		n1 := lnForward(h, m.w(layer.ln1w, d), m.w(layer.ln1b, d), t, d)
		ay, attn := mhaForward(n1.y,
			m.w(layer.wq, d*d), m.w(layer.wk, d*d), m.w(layer.wv, d*d), m.w(layer.wo, d*d),
			m.w(layer.bq, d), m.w(layer.bk, d), m.w(layer.bv, d), m.w(layer.bo, d),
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
// words. nNeg <= 0 scores the whole lexicon. inv is 1 over the batch tokens.
// The returned value is the sum of token losses. Word-vector gradients
// accumulate into m.gVec, which this function does not clear.
func (m *lm) backward(tp lmTape, tgt []int, inv float32, rng *rand.Rand, nNeg int) float32 {
	t, d := len(tp.ids), m.d
	if len(tgt) != t {
		panic("target length")
	}
	scale := fsqrt(float32(d))
	dPred := make([]float32, t*d)
	var nll float32
	for i := 0; i < t; i++ {
		pred := tp.pred[i*d : (i+1)*d]
		classes := m.classes(tgt[i], rng, nNeg)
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
// shared stack. The result is the gradient at the input vectors, before
// position is added. Position gradients are added into m.g.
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
	gPos := m.dw(m.pos, m.ctx*d)
	for i := 0; i < t; i++ {
		axpy(1, dH[i*d:(i+1)*d], gPos[i*d:(i+1)*d])
	}
	return dH
}

// codes caches one word vector per parameter index. The value channel is 0.
// The caller writes the parameter into that channel when building a token.
func (m *lm) codes() []float32 {
	if m.code != nil {
		return m.code
	}
	d := m.d
	code := make([]float32, len(m.p)*d)
	for i := range m.p {
		wordVector(strconv.Itoa(i), code[i*d:(i+1)*d])
	}
	m.code = code
	return code
}

// batchLoss runs mixed windows. words and weights select which losses are
// applied. The target is a detached copy of the parameters. Word-vector
// gradients replace m.gVec. Transformer gradients accumulate into m.g.
// The returned losses are means over the positions that contribute.
func (m *lm) batchLoss(batch []example, target []float32, words, weights bool, rng *rand.Rand, nNeg int) (nll, mse, rel float32) {
	for i := range m.gVec {
		m.gVec[i] = 0
	}
	nWord, nWeight := 0, 0
	for _, ex := range batch {
		for i := range ex.in {
			if ex.param != nil && ex.param[i] >= 0 {
				nWeight++
			} else {
				nWord++
			}
		}
	}
	if weights && nWeight > 0 && len(target) != len(m.p) {
		panic("reconstruct target")
	}
	var invNLL, invMSE float32
	if nWord > 0 {
		invNLL = 1 / float32(nWord)
	}
	if nWeight > 0 {
		invMSE = 2 / float32(nWeight)
	}
	var sumNLL, sse, energy float32
	for _, ex := range batch {
		tp := m.forwardEx(ex)
		nl, ss, en := m.backwardEx(tp, ex.tgt, target, invNLL, invMSE, rng, nNeg, words, weights)
		sumNLL += nl
		sse += ss
		energy += en
	}
	if nWord > 0 && words {
		nll = sumNLL / float32(nWord)
	}
	if nWeight > 0 && weights {
		mse = sse / float32(nWeight)
	}
	if energy == 0 {
		return nll, mse, 0
	}
	rel = fsqrt(sse / energy)
	return nll, mse, rel
}

// backwardEx backpropagates one mixed window.
// Weight positions add mean squared error on the value channel.
// Word positions add next-word loss against tgt. The returned sums are unnormalized.
func (m *lm) backwardEx(tp lmTape, tgt []int, target []float32, invNLL, invMSE float32, rng *rand.Rand, nNeg int, words, weights bool) (nll, sse, energy float32) {
	d := m.d
	t := len(tp.pred) / d
	if len(tp.ids) != t || len(tgt) != t {
		panic("id length")
	}
	value := d - 1
	scale := fsqrt(float32(d))
	dPred := make([]float32, t*d)
	for i := 0; i < t; i++ {
		if tp.param != nil && tp.param[i] >= 0 {
			if !weights {
				continue
			}
			pi := tp.param[i]
			diff := tp.pred[i*d+value] - target[pi]
			sse += diff * diff
			energy += target[pi] * target[pi]
			dPred[i*d+value] = diff * invMSE
			continue
		}
		if !words {
			continue
		}
		pred := tp.pred[i*d : (i+1)*d]
		classes := m.classes(tgt[i], rng, nNeg)
		nll += m.scoreGrad(pred, dPred[i*d:(i+1)*d], tgt[i], classes, scale, invNLL)
	}
	dH := m.backwardPred(tp, dPred)
	for i := 0; i < t; i++ {
		if tp.param != nil && tp.param[i] >= 0 {
			if weights {
				m.g[tp.param[i]] += dH[i*d+value]
			}
			continue
		}
		id := tp.ids[i]
		axpy(1, dH[i*d:(i+1)*d], m.gVec[id*d:(id+1)*d])
	}
	return nll, sse, energy
}

// classes is the target followed by other word ids. nNeg <= 0, or a request
// for every other word, returns the whole lexicon.
func (m *lm) classes(tgt int, rng *rand.Rand, nNeg int) []int {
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
	for len(ids) < nNeg+1 {
		id := rng.Intn(m.words)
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
		s := dot32(pred, m.vecs[base:base+d]) * scale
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
		ds := scores[k] * invSum
		if k == tIndex {
			ds -= 1
		}
		ds *= inv * scale
		base := id * d
		axpy(ds, m.vecs[base:base+d], dPred)
		axpy(ds, pred, m.gVec[base:base+d])
	}
	return max + flog(sum) - tgtScore
}

// normalizeVecs puts the direction of every word vector back on the unit
// sphere and clears the value channel.
func (m *lm) normalizeVecs() {
	d := m.d
	last := d - 1
	for i := 0; i < m.words; i++ {
		row := m.vecs[i*d : (i+1)*d]
		dir := row[:last]
		sum := sumsq(dir)
		row[last] = 0
		if sum == 0 {
			continue
		}
		scale(1/fsqrt(sum), dir)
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
		m.dw(layer.bq, d), m.dw(layer.bk, d), m.dw(layer.bv, d), m.dw(layer.bo, d), dR1)
	dIn := lnBackward(tp.ln1, m.w(layer.ln1w, d), m.dw(layer.ln1w, d), m.dw(layer.ln1b, d), dN1)
	for i := range dIn {
		dIn[i] += dR1[i]
	}
	return dIn
}

// nll is the mean next-word loss. nNeg <= 0 scores every word vector.
// Transformer gradients accumulate into m.g. Word-vector gradients replace m.gVec.
func (m *lm) nll(batch []example, rng *rand.Rand, nNeg int) float32 {
	for i := range m.gVec {
		m.gVec[i] = 0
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
		sum += m.backward(tp, ex.tgt, inv, rng, nNeg)
	}
	return sum / float32(n)
}

// sample continues prompt by n tokens. Each step predicts a vector and
// picks a word near it. temp scales the similarities. topK keeps only the
// nearest words; zero or a topK at least as wide as the lexicon keeps every word.
func (m *lm) sample(rng *rand.Rand, prompt []int, n int, temp float32, topK int) []int {
	if temp <= 0 {
		temp = 1
	}
	ids := append([]int(nil), prompt...)
	if len(ids) == 0 {
		ids = []int{0}
	}
	scores := make([]float32, m.words)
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
			scores[i] = dot32(pred, m.vecs[base:base+m.d]) * scale
		}
		ids = append(ids, sampleRow(rng, scores, temp, topK))
	}
	return ids
}

func sampleRow(rng *rand.Rand, logits []float32, temp float32, topK int) int {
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
	r := float32(rng.Float64()) * sum
	var acc float32
	for i, p := range probs {
		acc += p
		if r <= acc {
			return i
		}
	}
	return len(row) - 1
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

func mhaForward(x, wq, wk, wv, wo, bq, bk, bv, bo []float32, t, d, h int) ([]float32, mhaTape) {
	dh := d / h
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
				qs := q[i*d+head*dh : i*d+head*dh+dh]
				ks := k[j*d+head*dh : j*d+head*dh+dh]
				s := dot32(qs, ks) * scale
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

func mhaBackward(tp mhaTape, wq, wk, wv, wo, gq, gk, gv, gwo, gbq, gbk, gbv, gbo, dy []float32) []float32 {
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
	dQ := make([]float32, t*d)
	dK := make([]float32, t*d)
	for head := 0; head < h; head++ {
		for i := 0; i < t; i++ {
			base := (head*t + i) * t
			dot := dot32(tp.attn[base:base+i+1], dAttn[base:base+i+1])
			qrow := tp.q[i*d+head*dh : i*d+head*dh+dh]
			dq := dQ[i*d+head*dh : i*d+head*dh+dh]
			for j := 0; j <= i; j++ {
				dS := tp.attn[base+j] * (dAttn[base+j] - dot) * scale
				krow := tp.k[j*d+head*dh : j*d+head*dh+dh]
				axpy(dS, krow, dq)
				axpy(dS, qrow, dK[j*d+head*dh:j*d+head*dh+dh])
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
