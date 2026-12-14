// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

func TestWeightsRoundTrip(t *testing.T) {
	cfg := lmConfig{words: 4, ctx: 4, d: 4, heads: 2, dff: 4, layers: 1}
	vecs := unitVecs(4, 4, 3)
	lex := &lexicon{
		tok:   []string{"To", "be", ",", "\n"},
		id:    map[string]int{"To": 0, "be": 1, ",": 2, "\n": 3},
		vec:   vecs,
		width: 4,
	}
	rng := rand.New(rand.NewSource(1))
	net := newLM(cfg, vecs, rng)
	net.p[0] = 0.25
	net.p[len(net.p)-1] = -0.5
	net.vecs[1] = 0.125
	net.bias[2] = -1.25
	path := filepath.Join(t.TempDir(), "ego.weights")
	if err := saveWeights(path, net, lex); err != nil {
		t.Fatal(err)
	}
	got, gotLex, err := loadWeights(path)
	if err != nil {
		t.Fatal(err)
	}
	if got.words != net.words || got.ctx != net.ctx || got.d != net.d || got.heads != net.heads || got.dff != net.dff || len(got.layers) != len(net.layers) {
		t.Fatalf("config words %d ctx %d d %d heads %d ff %d layers %d", got.words, got.ctx, got.d, got.heads, got.dff, len(got.layers))
	}
	if len(got.p) != len(net.p) {
		t.Fatalf("parameters %d", len(got.p))
	}
	for i := range net.p {
		if got.p[i] != net.p[i] {
			t.Fatalf("param %d got %.8g want %.8g", i, got.p[i], net.p[i])
		}
	}
	for i := range net.vecs {
		if got.vecs[i] != net.vecs[i] {
			t.Fatalf("vec %d got %.8g want %.8g", i, got.vecs[i], net.vecs[i])
		}
	}
	for i := range net.bias {
		if got.bias[i] != net.bias[i] {
			t.Fatalf("bias %d got %.8g want %.8g", i, got.bias[i], net.bias[i])
		}
	}
	for i, s := range lex.tok {
		if gotLex.tok[i] != s || gotLex.id[s] != i {
			t.Fatalf("token %d %q", i, gotLex.tok[i])
		}
	}
	want, err := continuePrompt(net, lex, "To be,", 5, rand.New(rand.NewSource(1)))
	if err != nil {
		t.Fatal(err)
	}
	text, err := continuePrompt(got, gotLex, "To be,", 5, rand.New(rand.NewSource(1)))
	if err != nil {
		t.Fatal(err)
	}
	if text != want {
		t.Fatalf("sample %q want %q", text, want)
	}
	if _, err := continuePrompt(got, gotLex, "Hamlet", 5, rand.New(rand.NewSource(1))); err == nil {
		t.Fatal("missing word was accepted")
	}
}

func TestWeightsRejectsBadFile(t *testing.T) {
	dir := t.TempDir()
	bad := filepath.Join(dir, "bad.weights")
	if err := os.WriteFile(bad, []byte("NOPE"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadWeights(bad); err == nil {
		t.Fatal("bad magic was accepted")
	}
	short := filepath.Join(dir, "short.weights")
	if err := os.WriteFile(short, []byte(weightsMagic), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadWeights(short); err == nil {
		t.Fatal("short file was accepted")
	}
}

func TestWeightsDuplicateWord(t *testing.T) {
	cfg := lmConfig{words: 2, ctx: 2, d: 2, heads: 1, dff: 2, layers: 1}
	vecs := unitVecs(2, 2, 1)
	lex := &lexicon{tok: []string{"a", "b"}, id: map[string]int{"a": 0, "b": 1}, vec: vecs, width: 2}
	net := newLM(cfg, vecs, rand.New(rand.NewSource(1)))
	path := filepath.Join(t.TempDir(), "ego.weights")
	if err := saveWeights(path, net, lex); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if raw[len(raw)-1] != 'b' {
		t.Fatalf("tail %q", raw[len(raw)-5:])
	}
	raw[len(raw)-1] = 'a'
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadWeights(path); err == nil {
		t.Fatal("duplicate word was accepted")
	}
}
