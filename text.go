// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"encoding/binary"
	"hash/fnv"
	"math/rand"
	"sort"
	"strings"
	"unicode"
)

// lexicon maps word tokens to ids and to unit vectors of width `width`.
// There is no unknown-token id. A word that was not kept has no entry.
type lexicon struct {
	tok   []string
	id    map[string]int
	vec   []float32
	width int
}

// tokenize splits text into words. Apostrophes and hyphens stay inside a
// word. Other punctuation is its own token, and a newline is a token.
func tokenize(s string) []string {
	var out []string
	var buf []rune
	flush := func() {
		if len(buf) == 0 {
			return
		}
		out = append(out, string(buf))
		buf = buf[:0]
	}
	for _, r := range s {
		switch {
		case r == '\n':
			flush()
			out = append(out, "\n")
		case unicode.IsLetter(r) || unicode.IsDigit(r) || r == '\'' || r == '’' || r == '-':
			buf = append(buf, r)
		case unicode.IsSpace(r):
			flush()
		default:
			flush()
			out = append(out, string(r))
		}
	}
	flush()
	return out
}

// buildVocab keeps the most frequent tokens and gives each a unit vector
// of the given width. size <= 0 keeps every distinct token. A newline is
// kept when the text has one, so line breaks survive a cap.
func buildVocab(pieces []string, size, width int) *lexicon {
	if width < 1 {
		panic("vector width")
	}
	if size < 0 {
		panic("vocab size")
	}
	counts := make(map[string]int)
	for _, p := range pieces {
		counts[p]++
	}
	type pair struct {
		s string
		n int
	}
	ranked := make([]pair, 0, len(counts))
	for s, n := range counts {
		ranked = append(ranked, pair{s, n})
	}
	sort.Slice(ranked, func(i, j int) bool {
		if ranked[i].n != ranked[j].n {
			return ranked[i].n > ranked[j].n
		}
		return ranked[i].s < ranked[j].s
	})
	limit := len(ranked)
	if size > 0 && size < limit {
		limit = size
	}
	lex := &lexicon{
		tok:   make([]string, 0, limit),
		id:    make(map[string]int, limit),
		width: width,
	}
	add := func(s string) {
		if _, ok := lex.id[s]; ok {
			return
		}
		if size > 0 && len(lex.tok) >= size {
			return
		}
		lex.id[s] = len(lex.tok)
		lex.tok = append(lex.tok, s)
	}
	if counts["\n"] > 0 {
		add("\n")
	}
	for _, p := range ranked {
		add(p.s)
	}
	lex.vec = make([]float32, len(lex.tok)*width)
	for i, s := range lex.tok {
		wordVector(s, lex.vec[i*width:(i+1)*width])
	}
	return lex
}

// wordVector writes the initial unit vector for s. The vector is the
// normalized sum of character n-grams, so related spellings start near
// each other. Training moves it.
func wordVector(s string, dst []float32) {
	for i := range dst {
		dst[i] = 0
	}
	marked := []rune("<" + s + ">")
	add := func(g []rune) {
		h := fnv.New64a()
		_, _ = h.Write([]byte(string(g)))
		rng := rand.New(rand.NewSource(int64(h.Sum64())))
		for i := range dst {
			dst[i] += float32(rng.NormFloat64())
		}
	}
	add(marked)
	for n := 3; n <= 5; n++ {
		if len(marked) < n {
			continue
		}
		for i := 0; i+n <= len(marked); i++ {
			add(marked[i : i+n])
		}
	}
	normalize32(dst)
}

// rowIdentity writes a unit vector that names one parameter row.
// The same row always gets the same vector.
func rowIdentity(dst []float32, row int) {
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], uint64(row))
	h := fnv.New64a()
	_, _ = h.Write([]byte{0})
	_, _ = h.Write(b[:])
	rng := rand.New(rand.NewSource(int64(h.Sum64())))
	for i := range dst {
		dst[i] = float32(rng.NormFloat64())
	}
	normalize32(dst)
}

func normalize32(dst []float32) {
	var sum float32
	for _, v := range dst {
		sum += v * v
	}
	if sum == 0 {
		return
	}
	inv := 1 / fsqrt(sum)
	for i := range dst {
		dst[i] *= inv
	}
}

func (lex *lexicon) encode(pieces []string) []int {
	ids := make([]int, len(pieces))
	for i, p := range pieces {
		id, ok := lex.id[p]
		if !ok {
			panic("unknown word")
		}
		ids[i] = id
	}
	return ids
}

// text joins ids the way tokenize split them.
func (lex *lexicon) text(ids []int) string {
	var b strings.Builder
	line := true
	for _, id := range ids {
		if id < 0 || id >= len(lex.tok) {
			continue
		}
		tok := lex.tok[id]
		if tok == "\n" {
			b.WriteByte('\n')
			line = true
			continue
		}
		if !line && !noSpaceBefore(tok) {
			b.WriteByte(' ')
		}
		b.WriteString(tok)
		line = false
	}
	return b.String()
}

func noSpaceBefore(tok string) bool {
	switch tok {
	case ",", ".", ";", ":", "!", "?", ")", "]", "}", "”", "’", "'":
		return true
	default:
		return false
	}
}
