// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"archive/tar"
	"archive/zip"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"strings"
)

const (
	corpusPath = "pg100.txt"
	booksPath  = "txt-files.tar.zip"
	extraBooks = 10
)

// learn runs one joint update and returns the losses from before each part.
// When recon is set, reconstruction runs first, on the same path as the
// language model, with the parameter rows in random order. It takes its own
// clipped step so the two losses do not share one clip. The language loss
// then takes a second step. Word vectors and biases take their own step at
// vecRate. Word vectors return to the unit sphere.
func learn(net *lm, opt, vecOpt, biasOpt *adam, batch []example, rate, vecRate float32, rng *rand.Rand, nNeg int, ns *noise, recon bool) (nll, mse, rel float32) {
	if recon {
		target := append([]float32(nil), net.p...)
		for i := range net.g {
			net.g[i] = 0
		}
		mse, rel = net.reconstruct(target, parameterRows(len(net.p), net.d, rng))
		opt.stepPlain(net.p, net.g, rate)
	}
	for i := range net.g {
		net.g[i] = 0
	}
	nll = net.nll(batch, rng, nNeg, ns)
	opt.stepPlain(net.p, net.g, rate)
	vecOpt.stepPlain(net.vecs, net.gVec, vecRate)
	biasOpt.stepPlain(net.bias, net.gBias, vecRate)
	net.normalizeVecs()
	return nll, mse, rel
}

// scheduledLR falls linearly from base to a tenth of base across steps.
func scheduledLR(base float32, step, steps int) float32 {
	if steps <= 1 {
		return base
	}
	frac := float32(step-1) / float32(steps-1)
	return base * (1 - 0.9*frac)
}

func loadCorpus(path string) ([]byte, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return []byte(stripGutenberg(string(b))), nil
}

// loadTrainingBooks is pg100.txt and then the first books in
// txt-files.tar.zip. Each book is its own string.
func loadTrainingBooks() ([]string, error) {
	body, err := loadCorpus(corpusPath)
	if err != nil {
		return nil, err
	}
	var books []string
	if s := strings.TrimSpace(string(body)); s != "" {
		books = append(books, s)
	}
	extra, err := readGutenberg(booksPath, extraBooks)
	if err != nil {
		return nil, err
	}
	books = append(books, extra...)
	if len(books) == 0 {
		return nil, fmt.Errorf("empty corpus")
	}
	return books, nil
}

// readGutenberg returns the prepared text of the first n books in
// txt-files.tar.zip. Books are the .txt members of txt-files.tar, in the
// order they are stored. Empty books are skipped and still count toward n.
func readGutenberg(path string, n int) ([]string, error) {
	if n < 1 {
		return nil, fmt.Errorf("need at least 1 book")
	}
	z, err := zip.OpenReader(path)
	if err != nil {
		return nil, err
	}
	defer z.Close()
	var member *zip.File
	for _, f := range z.File {
		if f.Name == "txt-files.tar" || strings.HasSuffix(f.Name, "/txt-files.tar") {
			member = f
			break
		}
	}
	if member == nil {
		return nil, fmt.Errorf("%s has no txt-files.tar", path)
	}
	r, err := member.Open()
	if err != nil {
		return nil, err
	}
	defer r.Close()
	return readBooks(tar.NewReader(r), n)
}

// readBooks prepares the first n .txt files from tr.
func readBooks(tr *tar.Reader, n int) ([]string, error) {
	var books []string
	got := 0
	for got < n {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		if !hdr.FileInfo().Mode().IsRegular() || !strings.HasSuffix(hdr.Name, ".txt") {
			continue
		}
		var buf strings.Builder
		if _, err := io.Copy(&buf, tr); err != nil {
			return nil, err
		}
		got++
		text := prepareBook(buf.String())
		if text == "" {
			continue
		}
		books = append(books, text)
	}
	if got < n {
		return nil, fmt.Errorf("txt-files.tar.zip has %d books, want %d", got, n)
	}
	return books, nil
}

// prepareBook strips a Project Gutenberg wrapper and normalizes newlines.
func prepareBook(s string) string {
	s = strings.ReplaceAll(s, "\r\n", "\n")
	s = strings.ReplaceAll(s, "\r", "\n")
	return strings.TrimSpace(stripGutenberg(s))
}

// stripGutenberg drops the Project Gutenberg header and footer when the
// standard markers are present. Text without them is returned unchanged.
func stripGutenberg(s string) string {
	const start = "*** START OF THE PROJECT GUTENBERG EBOOK"
	const end = "*** END OF THE PROJECT GUTENBERG EBOOK"
	if i := strings.Index(s, start); i >= 0 {
		rest := s[i+len(start):]
		if nl := strings.IndexByte(rest, '\n'); nl >= 0 {
			s = rest[nl+1:]
		} else {
			s = rest
		}
	}
	if i := strings.Index(s, end); i >= 0 {
		s = s[:i]
	}
	return s
}

// parameterRows is the order of width-d rows of a parameter vector.
// A non-nil rng shuffles that order. Every row appears once.
func parameterRows(n, d int, rng *rand.Rand) []int {
	if d < 1 || n < 1 {
		panic("parameter rows")
	}
	nTok := (n + d - 1) / d
	order := make([]int, nTok)
	for i := range order {
		order[i] = i
	}
	if rng != nil {
		rng.Shuffle(nTok, func(i, j int) {
			order[i], order[j] = order[j], order[i]
		})
	}
	return order
}

// holdOut keeps the last 5% of ids as a frozen slice. The training remainder
// stays at least two tokens when the book is long enough to split.
func holdOut(ids []int) (train, held []int) {
	if len(ids) < 4 {
		return append([]int(nil), ids...), nil
	}
	n := len(ids) / 20
	if n < 1 {
		n = 1
	}
	if len(ids)-n < 2 {
		n = len(ids) - 2
	}
	if n < 1 {
		return append([]int(nil), ids...), nil
	}
	return append([]int(nil), ids[:len(ids)-n]...), append([]int(nil), ids[len(ids)-n:]...)
}

// heldBatch cuts each held-out book into windows that stay inside that book.
func heldBatch(books [][]int, ctx int) []example {
	var out []example
	for _, ids := range books {
		for at := 0; at+1 < len(ids); {
			n := ctx
			if at+n >= len(ids) {
				n = len(ids) - at - 1
			}
			if n < 1 {
				break
			}
			in := make([]int, n)
			tgt := make([]int, n)
			for j := 0; j < n; j++ {
				in[j] = ids[at+j]
				tgt[j] = ids[at+j+1]
			}
			out = append(out, example{in: in, tgt: tgt})
			at += n
		}
	}
	return out
}

// nextBatch draws n windows. Each window is a random span inside one book,
// and its target is the following token. Books are chosen in proportion to
// how many spans they contain.
func nextBatch(books [][]int, ctx, n int, rng *rand.Rand) []example {
	if ctx < 1 || n < 1 || rng == nil {
		panic("batch")
	}
	weight := make([]int, len(books))
	total := 0
	for i, ids := range books {
		if len(ids) < 2 {
			continue
		}
		width := ctx
		if len(ids)-1 < width {
			width = len(ids) - 1
		}
		starts := len(ids) - width
		weight[i] = starts
		total += starts
	}
	if total == 0 {
		panic("corpus shorter than the context")
	}
	batch := make([]example, n)
	for i := 0; i < n; i++ {
		pick := rng.Intn(total)
		b := 0
		for pick >= weight[b] {
			pick -= weight[b]
			b++
		}
		ids := books[b]
		width := ctx
		if len(ids)-1 < width {
			width = len(ids) - 1
		}
		start := pick
		in := make([]int, width)
		tgt := make([]int, width)
		for j := 0; j < width; j++ {
			in[j] = ids[start+j]
			tgt[j] = ids[start+j+1]
		}
		batch[i] = example{in: in, tgt: tgt}
	}
	return batch
}

// noise draws word ids with probability proportional to count^0.75.
// A count of zero is never drawn.
type noise struct {
	alias []int
	prob  []float32
}

func newNoise(counts []int) *noise {
	n := len(counts)
	if n == 0 {
		return nil
	}
	w := make([]float64, n)
	var sum float64
	for i, c := range counts {
		if c > 0 {
			w[i] = math.Pow(float64(c), 0.75)
			sum += w[i]
		}
	}
	if sum == 0 {
		return nil
	}
	scaled := make([]float64, n)
	for i := range w {
		scaled[i] = w[i] * float64(n) / sum
	}
	prob := make([]float32, n)
	alias := make([]int, n)
	var small, large []int
	for i, s := range scaled {
		if s < 1 {
			small = append(small, i)
		} else {
			large = append(large, i)
		}
	}
	for len(small) > 0 && len(large) > 0 {
		s := small[len(small)-1]
		small = small[:len(small)-1]
		l := large[len(large)-1]
		large = large[:len(large)-1]
		prob[s] = float32(scaled[s])
		alias[s] = l
		scaled[l] += scaled[s] - 1
		if scaled[l] < 1 {
			small = append(small, l)
		} else {
			large = append(large, l)
		}
	}
	for _, i := range small {
		prob[i] = 1
	}
	for _, i := range large {
		prob[i] = 1
	}
	return &noise{alias: alias, prob: prob}
}

func (ns *noise) draw(rng *rand.Rand) int {
	i := rng.Intn(len(ns.alias))
	if rng.Float32() < ns.prob[i] {
		return i
	}
	return ns.alias[i]
}
