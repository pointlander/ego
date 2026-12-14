// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"archive/tar"
	"archive/zip"
	"fmt"
	"io"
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
// Reconstruction runs first, on the same path as the language model, with
// the parameter rows in random order. It takes its own clipped step so the
// two losses do not share one clip. The language loss then takes a second
// step. Word vectors take their own step and return to the unit sphere.
func learn(net *lm, opt, vecOpt *adam, batch []example, lr float32, rng *rand.Rand, nNeg int) (nll, mse, rel float32) {
	target := append([]float32(nil), net.p...)
	for i := range net.g {
		net.g[i] = 0
	}
	mse, rel = net.reconstruct(target, parameterRows(len(net.p), net.d, rng))
	opt.stepPlain(net.p, net.g, lr)
	for i := range net.g {
		net.g[i] = 0
	}
	nll = net.nll(batch, rng, nNeg)
	opt.stepPlain(net.p, net.g, lr)
	vecOpt.stepPlain(net.vecs, net.gVec, lr)
	net.normalizeVecs()
	return nll, mse, rel
}

func loadCorpus(path string) ([]byte, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return []byte(stripGutenberg(string(b))), nil
}

// loadTrainingText is pg100.txt followed by the first books in
// txt-files.tar.zip. A newline separates the texts.
func loadTrainingText() ([]byte, error) {
	body, err := loadCorpus(corpusPath)
	if err != nil {
		return nil, err
	}
	extra, err := readGutenberg(booksPath, extraBooks)
	if err != nil {
		return nil, err
	}
	if extra == "" {
		return body, nil
	}
	out := make([]byte, 0, len(body)+1+len(extra))
	out = append(out, body...)
	if len(body) == 0 || body[len(body)-1] != '\n' {
		out = append(out, '\n')
	}
	out = append(out, extra...)
	return out, nil
}

// readGutenberg returns the prepared text of the first n books in
// txt-files.tar.zip. Books are the .txt members of txt-files.tar, in the
// order they are stored. A newline separates books.
func readGutenberg(path string, n int) (string, error) {
	if n < 1 {
		return "", fmt.Errorf("need at least 1 book")
	}
	z, err := zip.OpenReader(path)
	if err != nil {
		return "", err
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
		return "", fmt.Errorf("%s has no txt-files.tar", path)
	}
	r, err := member.Open()
	if err != nil {
		return "", err
	}
	defer r.Close()
	return readBooks(tar.NewReader(r), n)
}

// readBooks prepares the first n .txt files from tr.
func readBooks(tr *tar.Reader, n int) (string, error) {
	var b strings.Builder
	got := 0
	for got < n {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return "", err
		}
		if !hdr.FileInfo().Mode().IsRegular() || !strings.HasSuffix(hdr.Name, ".txt") {
			continue
		}
		var buf strings.Builder
		if _, err := io.Copy(&buf, tr); err != nil {
			return "", err
		}
		got++
		text := prepareBook(buf.String())
		if text == "" {
			continue
		}
		if b.Len() > 0 {
			b.WriteByte('\n')
		}
		b.WriteString(text)
	}
	if got < n {
		return "", fmt.Errorf("txt-files.tar.zip has %d books, want %d", got, n)
	}
	return b.String(), nil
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

// nextBatch reads n non-overlapping windows of ctx tokens. Each window's
// target is the following token. The cursor wraps to the start of data.
func nextBatch(data []int, pos *int, ctx, n int) []example {
	need := ctx + 1
	if len(data) < need {
		panic("corpus shorter than the context")
	}
	batch := make([]example, n)
	for i := 0; i < n; i++ {
		if *pos+need > len(data) {
			*pos = 0
		}
		in := make([]int, ctx)
		tgt := make([]int, ctx)
		for j := 0; j < ctx; j++ {
			in[j] = data[*pos+j]
			tgt[j] = data[*pos+j+1]
		}
		batch[i] = example{in: in, tgt: tgt}
		*pos += ctx
	}
	return batch
}
