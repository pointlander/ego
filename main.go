// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"math"
	"math/rand"
	"os"
)

const (
	epochs     = 3
	batch      = 16
	lr         = 1e-3
	warmup     = 1200
	sampleTemp = 0.8
	sampleTopK = 40
	nNeg       = 64
)

func main() {
	raw, err := loadCorpus("pg100.txt")
	if err != nil {
		fmt.Fprintf(os.Stderr, "ego: %s\n", err)
		os.Exit(1)
	}
	pieces := tokenize(string(raw))
	lex := buildVocab(pieces, 0, vecWidth)
	ids := lex.encode(pieces)
	cfg := shakespeareConfig(len(lex.tok))
	need := (cfg.ctx+1)/2 + 1
	if len(ids) < need {
		fmt.Fprintf(os.Stderr, "ego: corpus is shorter than the context\n")
		os.Exit(1)
	}

	rng := rand.New(rand.NewSource(1))
	net := newLM(cfg, lex.vec, rng)
	opt := newAdam(len(net.p))
	vecOpt := newAdam(len(net.vecs))

	fmt.Printf("corpus %d bytes %d tokens words %d vector %d\n", len(raw), len(ids), len(lex.tok), lex.width)
	fmt.Printf("transformer parameters %d layers %d width %d ff %d heads %d context %d\n",
		len(net.p), len(net.layers), net.d, net.dff, net.heads, net.ctx)
	fmt.Printf("negatives %d chance nll %.2f\n", nNeg, math.Log(float64(nNeg+1)))

	var textPos, weightPos int
	for step := 1; step <= warmup; step++ {
		target := append([]float32(nil), net.p...)
		for i := range net.g {
			net.g[i] = 0
		}
		examples := nextMixed(ids, &textPos, &weightPos, net.ctx, batch, len(net.p))
		_, mse, rel := net.batchLoss(examples, target, false, true, nil, 0)
		if math.IsNaN(float64(mse)) {
			fmt.Printf("warmup %d diverged\n", step)
			os.Exit(1)
		}
		opt.stepPlain(net.p, net.g, lr)
		if step == 1 || step%200 == 0 {
			fmt.Printf("warmup %5d  recon %.6f  rel %.4f\n", step, mse, rel)
		}
	}
	textPos = 0

	nWord := (net.ctx + 1) / 2
	perStep := batch * nWord
	steps := epochs * len(ids) / perStep
	if steps < 1 {
		steps = 1
	}
	fmt.Printf("steps %d epochs %d\n", steps, epochs)

	prompt := lex.encode(tokenize("To be, or not to be, that is the"))
	for step := 1; step <= steps; step++ {
		examples := nextMixed(ids, &textPos, &weightPos, net.ctx, batch, len(net.p))
		loss, mse, rel := learn(net, opt, vecOpt, examples, lr, rng, nNeg)
		if math.IsNaN(float64(loss)) || math.IsNaN(float64(mse)) {
			fmt.Printf("step %d diverged\n", step)
			os.Exit(1)
		}
		if step == 1 || step%100 == 0 || step == steps {
			fmt.Printf("step %5d  nll %.4f  recon %.6f  rel %.4f\n", step, loss, mse, rel)
		}
		every := steps / 3
		if every < 1 {
			every = 1
		}
		if step%every == 0 || step == steps {
			got := net.sample(rng, prompt, 40, sampleTemp, sampleTopK)
			fmt.Printf("%s\n", lex.text(got))
		}
	}
}
