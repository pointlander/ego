// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
)

// weightsPath is the file written at the end of training and read by -infer.
const weightsPath = "ego.weights"

const weightsMagic = "EGO2"

// saveWeights writes the parameters, the word vectors, the biases, and the
// vocabulary. The word vectors and biases live outside the parameter vector.
func saveWeights(path string, net *lm, lex *lexicon) error {
	if net == nil || lex == nil || len(lex.tok) != net.words || len(net.vecs) != net.words*net.d || len(net.bias) != net.words {
		return fmt.Errorf("weights do not match the lexicon")
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	err = writeWeights(f, net, lex)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(path)
	}
	return err
}

func writeWeights(f *os.File, net *lm, lex *lexicon) error {
	w := bufio.NewWriter(f)
	if _, err := w.WriteString(weightsMagic); err != nil {
		return err
	}
	fields := []int{
		net.words, net.ctx, net.d, net.heads, net.dff, len(net.layers),
		len(net.p), len(net.vecs), len(lex.tok),
	}
	for _, v := range fields {
		if err := writeU32(w, v); err != nil {
			return err
		}
	}
	if err := writeF32(w, net.p); err != nil {
		return err
	}
	if err := writeF32(w, net.vecs); err != nil {
		return err
	}
	if err := writeF32(w, net.bias); err != nil {
		return err
	}
	for _, tok := range lex.tok {
		b := []byte(tok)
		if err := writeU32(w, len(b)); err != nil {
			return err
		}
		if _, err := w.Write(b); err != nil {
			return err
		}
	}
	return w.Flush()
}

// loadWeights reads a file written by saveWeights and builds a model ready to sample.
func loadWeights(path string) (*lm, *lexicon, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	return readWeights(f)
}

func readWeights(r io.Reader) (*lm, *lexicon, error) {
	magic := make([]byte, len(weightsMagic))
	if _, err := io.ReadFull(r, magic); err != nil {
		return nil, nil, weightsErr(err)
	}
	if string(magic) != weightsMagic {
		return nil, nil, fmt.Errorf("bad weights")
	}
	words, err := readU32(r)
	if err != nil {
		return nil, nil, weightsErr(err)
	}
	ctx, err := readU32(r)
	if err != nil {
		return nil, nil, weightsErr(err)
	}
	d, err := readU32(r)
	if err != nil {
		return nil, nil, weightsErr(err)
	}
	heads, err := readU32(r)
	if err != nil {
		return nil, nil, weightsErr(err)
	}
	dff, err := readU32(r)
	if err != nil {
		return nil, nil, weightsErr(err)
	}
	layers, err := readU32(r)
	if err != nil {
		return nil, nil, weightsErr(err)
	}
	nParam, err := readU32(r)
	if err != nil {
		return nil, nil, weightsErr(err)
	}
	nVec, err := readU32(r)
	if err != nil {
		return nil, nil, weightsErr(err)
	}
	nTok, err := readU32(r)
	if err != nil {
		return nil, nil, weightsErr(err)
	}
	cfg := lmConfig{words: words, ctx: ctx, d: d, heads: heads, dff: dff, layers: layers}
	if cfg.words < 1 || cfg.ctx < 1 || cfg.d < 1 || cfg.heads < 1 || cfg.d%cfg.heads != 0 || cfg.dff < 1 || cfg.layers < 1 {
		return nil, nil, fmt.Errorf("bad weights")
	}
	if nTok != cfg.words || nVec != cfg.words*cfg.d || nParam != lmParams(cfg) {
		return nil, nil, fmt.Errorf("bad weights")
	}
	p := make([]float32, nParam)
	if err := readF32(r, p); err != nil {
		return nil, nil, weightsErr(err)
	}
	vecs := make([]float32, nVec)
	if err := readF32(r, vecs); err != nil {
		return nil, nil, weightsErr(err)
	}
	bias := make([]float32, words)
	if err := readF32(r, bias); err != nil {
		return nil, nil, weightsErr(err)
	}
	tok := make([]string, 0, nTok)
	id := make(map[string]int, nTok)
	for i := 0; i < nTok; i++ {
		n, err := readU32(r)
		if err != nil {
			return nil, nil, weightsErr(err)
		}
		if n > 1<<20 {
			return nil, nil, fmt.Errorf("bad weights")
		}
		b := make([]byte, n)
		if _, err := io.ReadFull(r, b); err != nil {
			return nil, nil, weightsErr(err)
		}
		s := string(b)
		if _, ok := id[s]; ok {
			return nil, nil, fmt.Errorf("weights: duplicate word %q", s)
		}
		id[s] = len(tok)
		tok = append(tok, s)
	}
	lex := &lexicon{tok: tok, id: id, vec: vecs, width: d}
	net := newLM(cfg, vecs, rand.New(rand.NewSource(1)))
	copy(net.p, p)
	copy(net.bias, bias)
	return net, lex, nil
}

// continuePrompt draws several continuations and returns the prompt plus the
// continuation with the highest probability.
func continuePrompt(net *lm, lex *lexicon, prompt string, n int, rng *rand.Rand) (string, error) {
	pieces := tokenize(prompt)
	ids := make([]int, len(pieces))
	for i, p := range pieces {
		id, ok := lex.id[p]
		if !ok {
			return "", fmt.Errorf("unknown word %q", p)
		}
		ids[i] = id
	}
	return lex.text(net.sampleBest(rng, ids, n, sampleRollouts, sampleTemp, sampleTopK)), nil
}

func weightsErr(err error) error {
	if err == io.EOF || err == io.ErrUnexpectedEOF {
		return fmt.Errorf("weights: file is short")
	}
	return err
}

func writeU32(w io.Writer, v int) error {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], uint32(v))
	_, err := w.Write(b[:])
	return err
}

func readU32(r io.Reader) (int, error) {
	var b [4]byte
	if _, err := io.ReadFull(r, b[:]); err != nil {
		return 0, err
	}
	return int(binary.LittleEndian.Uint32(b[:])), nil
}

func writeF32(w io.Writer, v []float32) error {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(x))
	}
	_, err := w.Write(b)
	return err
}

func readF32(r io.Reader, v []float32) error {
	b := make([]byte, 4*len(v))
	if _, err := io.ReadFull(r, b); err != nil {
		return err
	}
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return nil
}
