// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

func TestPrepareBook(t *testing.T) {
	in := "pre\r\n*** START OF THE PROJECT GUTENBERG EBOOK X\r\nHello.\r\n*** END OF THE PROJECT GUTENBERG EBOOK X\r\nlicense"
	if got := prepareBook(in); got != "Hello." {
		t.Fatalf("%q", got)
	}
}

func TestReadGutenbergTakesFirstBooks(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "txt-files.tar.zip")
	var tarBuf bytes.Buffer
	tw := tar.NewWriter(&tarBuf)
	add := func(name, body string, dir bool) {
		t.Helper()
		b := []byte(body)
		hdr := &tar.Header{Name: name, Mode: 0o644, Size: int64(len(b))}
		if dir {
			hdr.Typeflag = tar.TypeDir
			hdr.Mode = 0o755
			hdr.Size = 0
			b = nil
		}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write(b); err != nil {
			t.Fatal(err)
		}
	}
	add("cache/epub/1/notes.dat", "skip me", false)
	add("cache/epub/1/pg1.txt", "HEADER\n*** START OF THE PROJECT GUTENBERG EBOOK X\nAlpha.\n*** END OF THE PROJECT GUTENBERG EBOOK X\nlicense", false)
	add("cache/epub/2/", "", true)
	add("cache/epub/2/pg2.txt", "Beta.", false)
	add("cache/epub/3/pg3.txt", "Gamma.", false)
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	zw := zip.NewWriter(f)
	w, err := zw.Create("txt-files.tar")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write(tarBuf.Bytes()); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	got, err := readGutenberg(path, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0] != "Alpha." || got[1] != "Beta." {
		t.Fatalf("readGutenberg = %#v", got)
	}
	if _, err := readGutenberg(path, 4); err == nil {
		t.Fatal("expected an error when fewer than 4 books are present")
	}
}

func TestHoldOutKeepsTheTail(t *testing.T) {
	ids := make([]int, 100)
	for i := range ids {
		ids[i] = i
	}
	train, held := holdOut(ids)
	if len(train) != 95 || len(held) != 5 || held[0] != 95 || train[94] != 94 {
		t.Fatalf("train %d held %v", len(train), held)
	}
}

func TestBatchStaysInBook(t *testing.T) {
	books := [][]int{
		{1, 1, 1, 1, 1, 1},
		{2, 2, 2, 2, 2, 2},
	}
	rng := rand.New(rand.NewSource(1))
	batch := nextBatch(books, 4, 40, rng)
	if len(batch) != 40 {
		t.Fatalf("batch %d", len(batch))
	}
	for _, ex := range batch {
		if len(ex.in) != 4 || len(ex.tgt) != 4 {
			t.Fatalf("window %d", len(ex.in))
		}
		want := ex.in[0]
		for _, id := range ex.in {
			if id != want {
				t.Fatal("window crossed books")
			}
		}
		for _, id := range ex.tgt {
			if id != want {
				t.Fatal("target crossed books")
			}
		}
	}
}

func TestNoisePrefersFrequentWords(t *testing.T) {
	ns := newNoise([]int{1000, 1, 1, 1})
	rng := rand.New(rand.NewSource(1))
	hit := 0
	for range 400 {
		if ns.draw(rng) == 0 {
			hit++
		}
	}
	if hit < 300 {
		t.Fatalf("frequent draws %d", hit)
	}
	quiet := newNoise([]int{0, 5, 5})
	for range 200 {
		if quiet.draw(rng) == 0 {
			t.Fatal("a zero count was drawn")
		}
	}
}

func TestHeldBatchStaysInBook(t *testing.T) {
	got := heldBatch([][]int{{1, 1, 1, 1, 1}, {2, 2, 2}}, 3)
	if len(got) != 3 {
		t.Fatalf("windows %d", len(got))
	}
	for _, ex := range got {
		want := ex.in[0]
		for i, id := range ex.in {
			if id != want || ex.tgt[i] != want {
				t.Fatal("window crossed books")
			}
		}
	}
}

func TestScheduledLR(t *testing.T) {
	if scheduledLR(1, 1, 1) != 1 {
		t.Fatal("single step")
	}
	end := scheduledLR(1e-3, 8, 8)
	if math.Abs(float64(end-1e-4)) > 1e-8 {
		t.Fatalf("end %.8g", end)
	}
}
