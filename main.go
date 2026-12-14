// Copyright 2026 The Ego Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
)

const (
	epochs         = 8
	batch          = 16
	lr             = 1e-3
	vecLRScale     = 0.1
	warmup         = 1200
	reconEvery     = 8
	reconKeep      = 0.05
	sampleTemp     = 0.8
	sampleTopK     = 40
	sampleLen      = 40
	sampleRollouts = 32
	nNeg           = 256
)

func main() {
	inferMode := flag.Bool("infer", false, "continue a prompt from the saved weights")
	prompt := flag.String("prompt", "", "text to continue")
	flag.Parse()
	if *prompt != "" && !*inferMode {
		fmt.Fprintf(os.Stderr, "ego: -prompt requires -infer\n")
		os.Exit(1)
	}
	if *inferMode {
		if err := infer(weightsPath, *prompt); err != nil {
			fmt.Fprintf(os.Stderr, "ego: %s\n", err)
			os.Exit(1)
		}
		return
	}

	texts, err := loadTrainingBooks()
	if err != nil {
		fmt.Fprintf(os.Stderr, "ego: %s\n", err)
		os.Exit(1)
	}
	var pieces []string
	bookPieces := make([][]string, len(texts))
	rawBytes := 0
	for i, text := range texts {
		bookPieces[i] = tokenize(text)
		pieces = append(pieces, bookPieces[i]...)
		rawBytes += len(text)
	}
	lex := buildVocab(pieces, 0, vecWidth)
	cfg := shakespeareConfig(len(lex.tok))
	trainDocs := make([][]int, len(bookPieces))
	heldDocs := make([][]int, len(bookPieces))
	counts := make([]int, len(lex.tok))
	trainTokens := 0
	heldTokens := 0
	for i, parts := range bookPieces {
		ids := lex.encode(parts)
		trainDocs[i], heldDocs[i] = holdOut(ids)
		trainTokens += len(trainDocs[i])
		heldTokens += len(heldDocs[i])
		for _, id := range trainDocs[i] {
			counts[id]++
		}
	}
	if trainTokens < cfg.ctx+1 {
		fmt.Fprintf(os.Stderr, "ego: corpus is shorter than the context\n")
		os.Exit(1)
	}

	rng := rand.New(rand.NewSource(1))
	net := newLM(cfg, lex.vec, rng)
	net.initBias(counts)
	ns := newNoise(counts)
	opt := newAdam(len(net.p))
	vecOpt := newAdam(len(net.vecs))
	biasOpt := newAdam(len(net.bias))
	heldEx := heldBatch(heldDocs, net.ctx)

	fmt.Printf("corpus %d bytes %d tokens train %d held %d words %d vector %d books %d\n",
		rawBytes, trainTokens+heldTokens, trainTokens, heldTokens, len(lex.tok), lex.width, len(texts))
	fmt.Printf("transformer parameters %d layers %d width %d ff %d heads %d context %d\n",
		len(net.p), len(net.layers), net.d, net.dff, net.heads, net.ctx)
	fmt.Printf("negatives %d\n", nNeg)

	var warmed float32
	for step := 1; step <= warmup; step++ {
		target := append([]float32(nil), net.p...)
		for i := range net.g {
			net.g[i] = 0
		}
		mse, rel := net.reconstruct(target, parameterRows(len(net.p), net.d, rng))
		warmed = rel
		if math.IsNaN(float64(mse)) {
			fmt.Printf("warmup %d diverged\n", step)
			os.Exit(1)
		}
		opt.stepPlain(net.p, net.g, lr)
		if step == 1 || step%200 == 0 {
			fmt.Printf("warmup %5d  recon %.6f  rel %.4f\n", step, mse, rel)
		}
	}

	perStep := batch * net.ctx
	steps := epochs * trainTokens / perStep
	if steps < 1 {
		steps = 1
	}
	fmt.Printf("steps %d epochs %d\n", steps, epochs)

	demo := lex.encode(tokenize("To be, or not to be, that is the"))
	lastRel := warmed
	for step := 1; step <= steps; step++ {
		rate := scheduledLR(lr, step, steps)
		doRecon := lastRel > reconKeep || step%reconEvery == 0
		examples := nextBatch(trainDocs, net.ctx, batch, rng)
		loss, mse, rel := learn(net, opt, vecOpt, biasOpt, examples, rate, rate*vecLRScale, rng, nNeg, ns, doRecon)
		if doRecon {
			lastRel = rel
		}
		if math.IsNaN(float64(loss)) || (doRecon && math.IsNaN(float64(mse))) {
			fmt.Printf("step %d diverged\n", step)
			os.Exit(1)
		}
		if step == 1 || step%100 == 0 || step == steps {
			if doRecon {
				fmt.Printf("step %5d  nll %.4f  recon %.6f  rel %.4f  lr %.6f\n", step, loss, mse, rel, rate)
			} else {
				fmt.Printf("step %5d  nll %.4f  lr %.6f\n", step, loss, rate)
			}
		}
		every := steps / 3
		if every < 1 {
			every = 1
		}
		if step%every == 0 || step == steps {
			if len(heldEx) > 0 {
				held := net.nll(heldEx, rand.New(rand.NewSource(1)), nNeg, ns)
				fmt.Printf("held nll %.4f\n", held)
			}
			got := net.sample(rng, demo, sampleLen, sampleTemp, sampleTopK)
			fmt.Printf("%s\n", lex.text(got))
		}
	}
	if err := saveWeights(weightsPath, net, lex); err != nil {
		fmt.Fprintf(os.Stderr, "ego: %s\n", err)
		os.Exit(1)
	}
	fmt.Printf("weights %s\n", weightsPath)
}

func infer(path, prompt string) error {
	net, lex, err := loadWeights(path)
	if err != nil {
		return err
	}
	text, err := continuePrompt(net, lex, prompt, sampleLen, rand.New(rand.NewSource(1)))
	if err != nil {
		return err
	}
	fmt.Printf("%s\n", text)
	return nil
}
