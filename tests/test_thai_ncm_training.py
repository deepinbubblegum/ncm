"""Verification tests for Thai+EN+Code tokenization and NCM generator target alignment."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.next_concept import NextConceptTransformer
from models.vqvae import VQVAE
from scripts.eval_thai_code import evaluate_pass1, evaluate_samples
from scripts.prepare_sft_data import _extract_fields
from scripts.prepare_text_data import THINK_SPECIAL_TOKENS, train_with_hf_tokenizers
from scripts.train_generator import build_target_layout, compute_loss
from scripts.train_grpo_ncm import (
    compute_sequence_code_logprobs,
    compute_verifiable_reward,
    group_relative_advantages,
)
from scripts.train_tokenizer import build_code_syntax_weights
from tokenization.bpe_tokenizer import BPETokenizer, THAI_CODE_PRETOKENIZE_PATTERN
from utils.train_utils import (
    EMA,
    init_generator_from_checkpoint,
    load_checkpoint,
    prune_step_checkpoints,
    save_checkpoint,
    strip_orig_mod_prefix,
    validate_generator_config,
)


def _make_tiny_vqvae_and_gen(query_level0=False, predict_level0=False, l0_ar=False, prefix_len=1):
    levels = [2, 4, 8]
    vq_vocab = [16, 20, 24]
    vqvae = VQVAE(
        in_vocab_size=64,
        context_length=8,
        embed_dim=16,
        vqvae_vocab_size=vq_vocab,
        n_layers=2,
        dec_layers=1,
        compression_factor=1,
        dropout=0.0,
        vector_quantizer_config=OmegaConf.create({
            "clss": "multiscale_residual_vector_quantizer",
            "decay": 0.99,
            "commitment_cost": 0.25,
            "levels": {"use_manual_levels": True, "manual_levels": levels},
        }),
    )
    gen_vocab = vq_vocab if query_level0 else vq_vocab[1:]
    model_cfg = OmegaConf.create({
        "n_layer": 2,
        "n_head": 2,
        "bias": True,
        "dropout": 0.0,
        "n_embd": 16,
        "context_length": prefix_len + 8,
        "prefix_len": prefix_len,
        "raw_token_prefix": True,
        "prefix_eos_token_id": 0,
        "prefix_pad_token_id": 1,
        "vocab_size": gen_vocab,
        "predict_level0": predict_level0,
        "query_level0": query_level0,
        "l0_autoregressive": l0_ar,
        "attn_pattern": "block_diagonal",
        "use_positional_encoding": True,
        "use_level_encoding": True,
        "use_rope": True,
        "rope_base": 10000,
        "use_qk_norm": True,
        "use_flex_attention": False,
        "tie_heads_to_codebook": False,
    })
    gen = NextConceptTransformer(vqvae_local=vqvae, config=model_cfg)
    cfg = OmegaConf.create({
        "vqvae": {
            "in_vocab_size": 64,
            "context_length": 8,
            "vqvae_vocab_size": vq_vocab,
            "vector_quantizer_config": {"levels": {"use_manual_levels": True, "manual_levels": levels}},
        },
        "tokenizer": {"checkpoint_path": "dummy.pt"},
        "model": model_cfg,
        "train": {
            "code_corruption_high": 0.1,
            "code_corruption_skip_level0": True,
            "label_smoothing": 0.0,
        },
    })
    return vqvae, gen, cfg


class TestThaiNCMTraining(unittest.TestCase):
    def test_unconditional_target_alignment_excludes_level0(self):
        vqvae, gen, cfg = _make_tiny_vqvae_and_gen(query_level0=False, predict_level0=False, prefix_len=1)
        x = torch.randint(2, 64, (2, 8))
        layout = build_target_layout(gen, cfg)
        vocab_sizes, level_slices = layout
        self.assertEqual([s[0] for s in level_slices], [1, 2])
        self.assertEqual(len(vocab_sizes), 12)  # 4 + 8, NOT 2 + 4 + 8
        loss, per_lvl = compute_loss(gen, x, cfg, layout=layout, return_per_level=True)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(list(per_lvl.keys()), ["L1", "L2"])

    def test_query_level0_conditional_alignment(self):
        _, gen, cfg = _make_tiny_vqvae_and_gen(query_level0=True, predict_level0=False, l0_ar=False, prefix_len=4)
        prefix = torch.randint(2, 64, (2, 4))
        pad_mask = torch.tensor([[False, False, True, True], [False, False, False, True]])
        target = torch.randint(2, 64, (2, 8))
        layout = build_target_layout(gen, cfg)
        _, level_slices = layout
        self.assertEqual([s[0] for s in level_slices], [0, 1, 2])
        loss, per_lvl = compute_loss(
            gen, target, cfg, prefix_tokens=prefix, prefix_pad_mask=pad_mask, layout=layout, return_per_level=True
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(list(per_lvl.keys()), ["L0", "L1", "L2"])

    def test_query_level0_ar_and_predict_level0(self):
        _, gen_ar, cfg_ar = _make_tiny_vqvae_and_gen(query_level0=True, predict_level0=False, l0_ar=True, prefix_len=4)
        prefix = torch.randint(2, 64, (2, 4))
        target = torch.randint(2, 64, (2, 8))
        loss_ar = compute_loss(gen_ar, target, cfg_ar, prefix_tokens=prefix)
        self.assertTrue(torch.isfinite(loss_ar))

        _, gen_p0, cfg_p0 = _make_tiny_vqvae_and_gen(query_level0=False, predict_level0=True, prefix_len=4)
        loss_p0, per_lvl = compute_loss(gen_p0, target, cfg_p0, prefix_tokens=prefix, return_per_level=True)
        self.assertTrue(torch.isfinite(loss_p0))
        self.assertEqual(list(per_lvl.keys()), ["L0", "L1", "L2"])

    def test_invalid_both_level0_modes_rejected(self):
        _, _, cfg = _make_tiny_vqvae_and_gen(query_level0=True, predict_level0=True, prefix_len=4)
        with self.assertRaises(ValueError):
            validate_generator_config(cfg)

    def test_thai_code_hf_bpe_keeps_combining_marks_and_roundtrips(self):
        corpus = [
            "<|user|>ช่วยเขียนฟังก์ชัน Python ที่หาค่าเฉลี่ย<|assistant|>",
            "<|think|>เราต้องรวมตัวเลขทั้งหมดแล้วหารด้วยจำนวนสมาชิก ระวังกรณีลิสต์ว่าง<|/think|>",
            "<|answer|>def mean(xs):\n    return sum(xs) / len(xs) if xs else 0.0<|/answer|>",
        ] * 10
        special = {"eos_token": "<|endoftext|>", "pad_token": "<|pad|>", **THINK_SPECIAL_TOKENS}
        vocab, merges, hf_tok = train_with_hf_tokenizers(
            iter(corpus),
            vocab_size=512,
            special_tokens=list(special.values()),
            max_docs=30,
            pretokenize_pattern=THAI_CODE_PRETOKENIZE_PATTERN,
        )
        tok = BPETokenizer(vocab, merges, special_tokens=special, pretokenize_pattern=THAI_CODE_PRETOKENIZE_PATTERN)
        sample = "<|think|>ไม่รู้เรื่องเลยครับ 12345\ndef f(x):\n    return x + 1<|/think|>"
        ids = tok.encode(sample)
        hf_ids = hf_tok.encode(sample).ids
        self.assertEqual(ids, hf_ids)
        self.assertEqual(tok.decode(ids, skip_special_tokens=False), sample)
        self.assertIn(tok.special_token_ids["<|think|>"], ids)
        self.assertIn(tok.special_token_ids["<|/think|>"], ids)

    def test_init_from_shifts_level_heads_and_level_embeddings(self):
        torch.manual_seed(42)
        _, src_gen, src_cfg = _make_tiny_vqvae_and_gen(query_level0=False, predict_level0=False, prefix_len=1)
        _, dst_gen, dst_cfg = _make_tiny_vqvae_and_gen(query_level0=True, predict_level0=False, l0_ar=True, prefix_len=4)

        orig_dst_head0 = dst_gen.lm_heads[0].weight.detach().clone()
        orig_dst_wle0 = dst_gen.transformer.wle.weight[0].detach().clone()
        orig_dst_l0q = dst_gen.l0_queries.detach().clone()
        src_head0 = src_gen.lm_heads[0].weight.detach().clone()
        src_head1 = src_gen.lm_heads[1].weight.detach().clone()
        src_wle = src_gen.transformer.wle.weight.detach().clone()
        src_block0 = src_gen.transformer.blocks[0].attn.c_attn.weight.detach().clone()

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "base_gen.pt"
            save_checkpoint(ckpt_path, src_gen, step=10, extra={"config": OmegaConf.to_container(src_cfg, resolve=True)})
            report = init_generator_from_checkpoint(ckpt_path, dst_gen, dst_cfg, map_location="cpu")

        self.assertEqual(report["level_shift"], 1)
        self.assertGreaterEqual(report["shifted_count"], 3)  # wle + lm_heads.0->1 + lm_heads.1->2
        self.assertIn("l0_queries", report["kept_fresh"])
        # Transformer block copied identically
        torch.testing.assert_close(dst_gen.transformer.blocks[0].attn.c_attn.weight, src_block0)
        # Shifted heads: src L1 (slot 0) -> dst L1 (slot 1), src L2 (slot 1) -> dst L2 (slot 2)
        torch.testing.assert_close(dst_gen.lm_heads[1].weight, src_head0)
        torch.testing.assert_close(dst_gen.lm_heads[2].weight, src_head1)
        # Level 0 head, level 0 embedding, and l0_queries kept fresh
        torch.testing.assert_close(dst_gen.lm_heads[0].weight, orig_dst_head0)
        torch.testing.assert_close(dst_gen.transformer.wle.weight[0], orig_dst_wle0)
        torch.testing.assert_close(dst_gen.l0_queries, orig_dst_l0q)
        # Shifted level embeddings: src[0:2] -> dst[1:3]
        torch.testing.assert_close(dst_gen.transformer.wle.weight[1:3], src_wle[0:2])

    def test_eval_thai_code_samples(self):
        samples = [
            {"output": "<|think|>ต้องตรวจสอบกรณีลิสต์ว่างแล้วคืนศูนย์ มิฉะนั้นหารผลรวมด้วยความยาว<|/think|><|answer|>```python\ndef avg(xs):\n    return sum(xs) / len(xs) if xs else 0.0\n```<|/answer|>"},
            {"output": "<|think|>First compute the sum and check empty list<|/think|><|answer|>```python\ndef bad(:\n    return 1\n```<|/answer|>"},
            {"output": "plain text without think tags"},
        ]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "samples.jsonl"
            p.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in samples), encoding="utf-8")
            metrics = evaluate_samples(p, min_thai_thought_ratio=0.6)
        self.assertEqual(metrics["n_samples"], 3)
        self.assertAlmostEqual(metrics["think_tag_rate"], 2 / 3, places=3)
        self.assertAlmostEqual(metrics["thai_thought_pass_rate"], 1 / 3, places=3)
        self.assertEqual(metrics["python_blocks_found"], 2)
        self.assertAlmostEqual(metrics["python_syntax_valid_rate"], 0.5, places=3)

    def test_restart_dead_codes_preserves_ema_scale(self):
        vqvae, _, _ = _make_tiny_vqvae_and_gen()
        vq = vqvae.vq
        vq.restart_threshold = 0.1
        ema_cs = getattr(vq, "ema_cluster_size_0")
        ema_w = getattr(vq, "ema_w_0")
        emb = vq.embeddings[0]
        ema_cs.fill_(0.05)  # below restart_threshold
        flat_in = torch.ones(4, vq.embed_dim) * 2.0
        vq._restart_dead_codes(flat_in, ema_cs, ema_w, emb)
        # ema_w / ema_cs must match the restarted embedding magnitude (2.0), not 2.0 / 0.1 = 20.0.
        torch.testing.assert_close(ema_w / ema_cs.unsqueeze(1), emb.weight.data)
        torch.testing.assert_close(emb.weight.data, torch.full_like(emb.weight.data, 2.0))

    def test_prune_step_checkpoints_keeps_latest_k_and_named_files(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for name in (
                "generator.pt",
                "generator_best.pt",
                "generator_step_100.pt",
                "generator_step_200.pt",
                "generator_step_300.pt",
                "generator_step_400.pt",
            ):
                (d / name).write_bytes(b"x")
            removed = prune_step_checkpoints(d, "generator", keep_last_k=2)
            self.assertEqual(len(removed), 2)
            remaining = sorted(p.name for p in d.iterdir())
            self.assertEqual(
                remaining,
                ["generator.pt", "generator_best.pt", "generator_step_300.pt", "generator_step_400.pt"],
            )

    def test_pass1_benchmark_references_all_pass(self):
        bench = Path("eval_data/thai_code_pass1.jsonl")
        res = evaluate_pass1(bench, use_reference=True, timeout_s=2.0)
        self.assertEqual(res["total"], 20)
        self.assertEqual(res["passed"], 20, msg=f"Failures: {res['failures']}")
        self.assertEqual(res["pass_at_1"], 1.0)

    def test_extract_fields_supports_chatml_messages_and_think_tags(self):
        rec = {
            "messages": [
                {"role": "system", "content": "คุณคือผู้ช่วยเขียนโค้ด Python"},
                {"role": "user", "content": "เขียนฟังก์ชันบวกเลข"},
                {"role": "assistant", "content": "<think>รับ a และ b แล้วคืนค่า a + b</think>\n```python\ndef add(a, b):\n    return a + b\n```"},
            ]
        }
        prompt, think, answer = _extract_fields(rec)
        self.assertIn("เขียนฟังก์ชันบวกเลข", prompt)
        self.assertIn("รับ a และ b", think)
        self.assertIn("def add(a, b):", answer)

    def test_entropy_gated_soft_decisions_extremes_and_generate(self):
        _, gen, _ = _make_tiny_vqvae_and_gen(query_level0=True, predict_level0=False, prefix_len=4)
        gen.eval()
        logits = torch.randn(2, 4, 16)
        hard_idx = logits.argmax(dim=-1)
        emb_w = gen.vqvae_local[0].vq.embeddings[0].weight.float()
        soft_emb = gen._soft_code_embedding(logits, 0, 1.0, hard_idx=hard_idx, entropy_threshold=0.0)
        hard_emb = gen._soft_code_embedding(logits, 0, 1.0, hard_idx=hard_idx, entropy_threshold=1.0)
        torch.testing.assert_close(hard_emb, torch.nn.functional.embedding(hard_idx, emb_w))
        self.assertFalse(torch.allclose(soft_emb, hard_emb))
        prefix = torch.randint(2, 64, (2, 4))
        out_idx, lat = gen.generate(
            None, prefix, temperature=0.8, top_k=8, top_p=0.95,
            soft_decisions=True, soft_temperature=1.0, soft_entropy_threshold=0.5,
            return_latent=True,
        )
        self.assertEqual(out_idx.shape, (2, 14))  # 2 + 4 + 8
        self.assertEqual(lat.shape, (2, 8, 16))

    def test_grpo_reward_advantages_and_logprobs_backward(self):
        tests = "assert add(2, 3) == 5"
        r_good, _ = compute_verifiable_reward(
            "<|think|>รับเลขสองตัวแล้วบวกกัน<|/think|><|answer|>```python\ndef add(a, b):\n    return a + b\n```<|/answer|>",
            tests,
        )
        r_code_only, _ = compute_verifiable_reward("```python\ndef add(a, b):\n    return a + b\n```", tests)
        r_bad, _ = compute_verifiable_reward("```python\ndef add(:\n```", tests)
        self.assertGreater(r_good, r_code_only)
        self.assertGreater(r_code_only, r_bad)
        adv = group_relative_advantages(torch.tensor([r_good, r_code_only, r_bad]))
        torch.testing.assert_close(adv.mean(), torch.tensor(0.0), atol=1e-5, rtol=0.0)

        vqvae, gen, cfg = _make_tiny_vqvae_and_gen(query_level0=True, predict_level0=False, prefix_len=4)
        layout = build_target_layout(gen, cfg)
        prefix = torch.randint(2, 64, (3, 4))
        pad_mask = torch.zeros(3, 4, dtype=torch.bool)
        code_idx = torch.randint(0, 16, (3, 14))
        lp = compute_sequence_code_logprobs(gen, vqvae, prefix, pad_mask, code_idx, cfg, layout)
        # Pad-aware log-prob downweights pure-pad target spans and still backprops finite grads.
        tok_ids = torch.tensor([
            [5, 6, 0, 1, 1, 1, 1, 1],
            [5, 6, 7, 8, 9, 0, 1, 1],
            [5, 6, 7, 8, 9, 10, 11, 0],
        ], dtype=torch.long)
        lp_pad = compute_sequence_code_logprobs(
            gen, vqvae, prefix, pad_mask, code_idx, cfg, layout,
            target_tok_ids=tok_ids, pad_id=1, pad_span_weight=0.1,
        )
        self.assertFalse(torch.allclose(lp_pad[0], lp[0]))
        loss = -(adv * lp_pad).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in gen.parameters()))

    def test_eval_gsm8k_th_extraction_and_scoring(self):
        from scripts.eval_gsm8k_th import extract_final_number, numbers_match, score_samples

        self.assertEqual(extract_final_number("วิธีทำ...\n#### 18"), 18.0)
        self.assertEqual(extract_final_number("ดังนั้น \\boxed{1,250.5}"), 1250.5)
        self.assertEqual(extract_final_number("คำตอบคือ 7.5 บาท"), 7.5)
        # Markdown bold + trailing check arithmetic must keep 7, not 10!
        self.assertEqual(extract_final_number("คำตอบคือ **7**\nตรวจ: 7+3=10"), 7.0)
        self.assertEqual(extract_final_number("คำตอบคือ **7**\nตรวจคำตอบ: 10"), 7.0)
        # Never leak numbers or #### tags from inside <|think|>!
        self.assertEqual(extract_final_number("<|think|>ตอนแรกได้ #### 99<|/think|><|answer|>คำตอบคือ 18<|/answer|>"), 18.0)
        self.assertIsNone(extract_final_number("<|think|>ตอนแรกได้ #### 99<|/think|>"))
        self.assertIsNone(extract_final_number("<|think|>กำลังคิด 12 + 34 = 46"))
        self.assertEqual(extract_final_number("<|think|>คิด 3+4=7<|/think|><|answer|>ได้ 7<|/answer|>"), 7.0)
        self.assertIsNone(extract_final_number("ไม่มีตัวเลขเลย"))
        self.assertTrue(numbers_match(42.0, 42.00001))
        self.assertFalse(numbers_match(42.0, 43.0))
        self.assertFalse(numbers_match(None, 42.0))

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            probs = [
                {"id": "g0", "prompt": "1+1=?", "gold_answer": 2.0},
                {"id": "g1", "prompt": "5*3=?", "gold_answer": 15.0},
                {"id": "g2", "prompt": "10-4=?", "gold_answer": 6.0},
            ]
            samps = [
                {"dataset_index": 0, "output": "<|think|>บวกเลขหนึ่งกับหนึ่งได้สอง<|/think|><|answer|>คำตอบคือ 2<|/answer|>"},
                {"dataset_index": 1, "output": "<|think|>multiply five by three<|/think|><|answer|>14<|/answer|>"},
                {"dataset_index": 2, "output": "คำตอบคือ 6"},
            ]
            pp = d / "probs.jsonl"
            sp = d / "samps.jsonl"
            pp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in probs), encoding="utf-8")
            sp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in samps), encoding="utf-8")
            rep = score_samples(pp, sp, min_thai_ratio=0.6)
        self.assertEqual(rep["total"], 3)
        self.assertEqual(rep["correct"], 2)
        self.assertEqual(rep["extracted"], 3)
        self.assertAlmostEqual(rep["accuracy"], round(2 / 3, 4), places=4)
        self.assertAlmostEqual(rep["think_tag_rate"], round(2 / 3, 4), places=4)
        self.assertAlmostEqual(rep["thai_thought_pass_rate"], round(1 / 3, 4), places=4)

    def test_grpo_step_uses_hard_diverse_rollouts(self):
        import ast, inspect, textwrap
        from scripts.train_grpo_ncm import _grpo_step

        tree = ast.parse(textwrap.dedent(inspect.getsource(_grpo_step)))
        found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "generate":
                for kw in node.keywords:
                    if kw.arg == "soft_decisions":
                        found.append(ast.literal_eval(kw.value))
        self.assertEqual(found, [False])

    def test_partial_asserts_signature_reward_and_pass_at_k(self):
        from scripts.eval_thai_code import evaluate_pass1, extract_expected_func_name, run_partial_asserts

        tests = "assert add(2, 3) == 5\nassert add(0, 0) == 0\nassert add(-1, 1) == 0"
        self.assertEqual(extract_expected_func_name(tests), "add")
        p_cnt, t_cnt, _ = run_partial_asserts("def add(a, b):\n    return 5", tests)
        self.assertEqual((p_cnt, t_cnt), (1, 3))
        p_full, t_full, _ = run_partial_asserts("def add(a, b):\n    return a + b", tests)
        self.assertEqual((p_full, t_full), (3, 3))
        p_fb, t_fb, _ = run_partial_asserts("def add(a, b):\n    return a + b", "x = 2\nassert add(x, 3) == 5")
        self.assertEqual((p_fb, t_fb), (1, 1))

        # Reward ordering: full > partial > sig_only > wrong_name > syntax_error
        r_full, inf_full = compute_verifiable_reward("```python\ndef add(a, b): return a + b\n```", tests)
        r_part, inf_part = compute_verifiable_reward("```python\ndef add(a, b): return 5\n```", tests)
        r_sig, inf_sig = compute_verifiable_reward("```python\ndef add(a, b): return 999\n```", tests)
        r_wrong, _ = compute_verifiable_reward("```python\ndef foo(a, b): return 999\n```", tests)
        r_syn, _ = compute_verifiable_reward("```python\ndef add(:\n```", tests)
        self.assertGreater(r_full, r_part)
        self.assertGreater(r_part, r_sig)
        self.assertGreater(r_sig, r_wrong)
        self.assertGreater(r_wrong, r_syn)
        self.assertEqual((inf_full["asserts_passed"], inf_full["asserts_total"]), (3, 3))
        self.assertEqual((inf_part["asserts_passed"], inf_part["asserts_total"]), (1, 3))
        self.assertEqual(inf_sig["r_sig"], 0.3)

        # Pass@k: first sample fails, second sample passes -> pass@1=0.0, pass@k=1.0
        from scripts.generate_two_stage import expand_records_for_k
        exp = expand_records_for_k([{"id": "p0"}, {"id": "p1"}], 3)
        self.assertEqual([(oi, si, r["id"]) for oi, si, r in exp], [
            (0, 0, "p0"), (0, 1, "p0"), (0, 2, "p0"),
            (1, 0, "p1"), (1, 1, "p1"), (1, 2, "p1"),
        ])
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            bench = d / "bench.jsonl"
            samps = d / "samps.jsonl"
            bench.write_text(json.dumps({"id": "p0", "reference": "def add(a, b): return a + b", "tests": tests}) + "\n", encoding="utf-8")
            samps.write_text(
                "\n".join([
                    json.dumps({"id": "p0", "dataset_index": 0, "output": "```python\ndef add(a, b): return 0\n```"}),
                    json.dumps({"id": "p0", "dataset_index": 0, "output": "```python\ndef add(a, b): return a + b\n```"}),
                ]) + "\n",
                encoding="utf-8",
            )
            res = evaluate_pass1(bench, samps)
        self.assertEqual(res["pass_at_1"], 0.0)
        self.assertEqual(res["pass_at_k"], 1.0)
        self.assertEqual((res["k_min"], res["k_max"]), (2, 2))

    def test_validate_dataset_pack_leakage_nfc_and_code_verify(self):
        from scripts.validate_dataset_pack import validate_pack

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            sft = d / "sft.jsonl"
            rl = d / "rl.jsonl"
            ev = d / "eval.jsonl"
            sft.write_text("\n".join([
                json.dumps({"id": "s0", "prompt": "เขียนฟังก์ชัน add_two", "think": "รับสองเลขแล้วบวกกัน", "answer": "```python\ndef add_two(a, b): return a + b\n```", "tests": "assert add_two(1, 2) == 3", "domain": "python_code"}, ensure_ascii=False),
                json.dumps({"id": "s1", "prompt": "สระอ\u0e4d\u0e32แตก", "think": "คิดภาษาไทย", "answer": "```python\ndef bad_fn(x): return x + 1\n```", "tests": "assert bad_fn(1) == 99", "domain": "python_code"}, ensure_ascii=False),
                json.dumps({"id": "s2", "instruction": "Write sq(x)", "output": "```python\ndef sq(x): return x * x\n```", "tests": "assert sq(3) == 9"}, ensure_ascii=False),
            ]), encoding="utf-8")
            rl.write_text(json.dumps({"id": "r0", "prompt": "เขียนฟังก์ชัน mul_two", "reference": "def mul_two(a, b): return a * b", "tests": "assert mul_two(2, 3) == 6"}, ensure_ascii=False) + "\n", encoding="utf-8")
            ev.write_text(json.dumps({"id": "e0", "prompt": "other prompt", "reference": "def add_two(a, b): return a + b", "tests": "assert add_two(2, 2) == 4"}, ensure_ascii=False) + "\n", encoding="utf-8")
            rep = validate_pack(sft_path=sft, rl_path=rl, exclude_paths=[ev], verify_code=True)
        self.assertEqual(rep["splits"]["sft"]["decomposed_sara_am_rows"], 1)
        self.assertEqual(rep["splits"]["sft"]["code_verified"], 3)
        self.assertEqual(rep["splits"]["sft"]["code_verify_passed"], 2)
        self.assertEqual(rep["splits"]["sft"]["unique_prompts"], 3)
        self.assertEqual(rep["splits"]["rl"]["code_verify_passed"], 1)
        self.assertEqual(rep["leakage"]["sft_x_rl_funcs_count"], 0)
        self.assertEqual(rep["leakage"]["sft_x_eval_funcs"], ["add_two"])
        self.assertEqual(rep["leakage"]["rl_x_eval_funcs_count"], 0)

    def test_build_code_syntax_weights(self):
        import pickle
        from scripts.eval_thai_code import _build_recon_problem
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            vocab = {0: b"<|endoftext|>", 1: b"def", 2: b"(", 3: b"    ", 4: b"\n", 5: b"hello"}
            (d / "bpe_vocab_6.pickle").write_bytes(pickle.dumps(vocab))
            w = build_code_syntax_weights(d, 6, 2.0, torch.device("cpu"))
            self.assertEqual(w.tolist(), [1.0, 1.0, 2.0, 2.0, 2.0, 1.0])
            w2 = build_code_syntax_weights(d, 6, 2.0, torch.device("cpu"), ident_weight=1.4)
            self.assertAlmostEqual(w2[0].item(), 1.0, places=5)
            self.assertAlmostEqual(w2[1].item(), 1.4, places=5)
            self.assertAlmostEqual(w2[2].item(), 2.0, places=5)
            self.assertAlmostEqual(w2[5].item(), 1.4, places=5)
        ref_code, harness = _build_recon_problem({
            "prompt": "def add(a, b):\n",
            "canonical_solution": "    return a + b\n",
            "test": "def check(c): assert c(2, 3) == 5",
            "entry_point": "add",
        })
        self.assertIn("def add(a, b):", ref_code)
        self.assertIn("return a + b", ref_code)
        self.assertIn("check(add)", harness)

    def test_ema_warmup_and_legacy_load(self):
        lin = torch.nn.Linear(4, 2)
        with torch.no_grad():
            lin.weight.zero_()
        ema = EMA(lin, decay=0.999, warmup=True)
        with torch.no_grad():
            lin.weight.fill_(10.0)
        ema.update(lin)
        # First update uses d = 2/11 (~0.1818), not 0.999!
        self.assertLess(ema.current_decay(), 0.2)
        self.assertGreater(ema.shadow["weight"].mean().item(), 8.0)

        # Legacy state dict without num_updates resumes at full decay.
        ema2 = EMA(lin, decay=0.999, warmup=True)
        ema2.load_state_dict({"decay": 0.999, "shadow": ema.shadow})
        self.assertEqual(ema2.current_decay(), 0.999)

    def test_strip_orig_mod_prefix_roundtrip(self):
        _, gen, _ = _make_tiny_vqvae_and_gen(query_level0=True, predict_level0=False, prefix_len=4)
        orig = gen.state_dict()
        wrapped = {f"transformer.blocks.0._orig_mod.{k[len('transformer.blocks.0.'):]}"
                   if k.startswith("transformer.blocks.0.") else k: v
                   for k, v in orig.items()}
        cleaned = strip_orig_mod_prefix(wrapped)
        self.assertEqual(set(cleaned.keys()), set(orig.keys()))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "compiled.pt"
            torch.save({"model": wrapped, "step": 5}, p)
            load_checkpoint(p, model=gen, strict=True)

    def test_extract_fields_prevents_alpaca_leak_and_compacts_thai_func_schema(self):
        alpaca = {
            "instruction": "Write add(a, b)",
            "input": "2, 3",
            "output": "def add(a, b):\n    return a + b",
            "prompt": "Below is an instruction...\n### Output:\ndef add(a, b):\n    return a + b",
        }
        p, _, a = _extract_fields(alpaca)
        self.assertNotIn("def add", p)
        self.assertIn("Write add(a, b)", p)
        self.assertIn("def add(a, b):", a)

        func_msg = {
            "messages": [
                {"role": "system", "content": "You are an expert AI assistant...\n<|functions_schema|>\ndef notify(x): pass\n<|/functions_schema|>"},
                {"role": "user", "content": "แจ้งเตือนทีม"},
                {"role": "assistant", "content": "```python\nnotify('team')\n```"},
            ]
        }
        p2, _, a2 = _extract_fields(func_msg)
        self.assertTrue(p2.startswith("แจ้งเตือนทีม"))
        self.assertNotIn("You are an expert AI assistant", p2)
        self.assertIn("def notify(x): pass", p2)
        self.assertIn("notify('team')", a2)

    def test_rmsnorm_preserves_bf16_and_block_diag_matches_dense(self):
        from models.common import RMSNorm
        from models.vae import RMSNorm as VaeRMSNorm
        xb = torch.randn(2, 4, 16, dtype=torch.bfloat16)
        self.assertEqual(RMSNorm(16)(xb).dtype, torch.bfloat16)
        self.assertEqual(VaeRMSNorm(16)(xb).dtype, torch.bfloat16)

        for query_l0, l0_ar, p_len, with_pad in (
            (False, False, 1, False),
            (True, False, 4, True),
            (True, True, 4, True),
        ):
            _, gen, _ = _make_tiny_vqvae_and_gen(query_level0=query_l0, predict_level0=False, l0_ar=l0_ar, prefix_len=p_len)
            gen.eval()
            t_len = sum(gen.levels) if query_l0 else sum(gen.levels[1:])
            x = torch.randn(2, p_len + t_len, 16)
            pmask = torch.tensor([[False, False, True, True], [False, False, False, True]]) if with_pad else None
            with torch.no_grad():
                out_fast = gen(x, prefix_pad_mask=pmask)
                gen.attn_pattern = "dense_ref"
                out_ref = gen(x, prefix_pad_mask=pmask)
            self.assertLess((out_fast - out_ref).abs().max().item(), 1e-5)

    def test_l0_ar_no_future_leak_with_post_upsample_conv(self):
        from models.next_concept import NextConceptTransformer
        from models.vqvae import VQVAE
        levels = [3, 6]
        vq_vocab = [16, 16]
        vqvae = VQVAE(
            in_vocab_size=32, context_length=6, embed_dim=16, vqvae_vocab_size=vq_vocab,
            n_layers=2, dec_layers=1, compression_factor=1, dropout=0.0,
            vector_quantizer_config=OmegaConf.create({
                "clss": "multiscale_residual_vector_quantizer", "decay": 0.99, "commitment_cost": 0.25,
                "levels": {"use_manual_levels": True, "manual_levels": levels},
            }),
        )
        mcfg = OmegaConf.create({
            "n_layer": 2, "n_head": 2, "bias": True, "dropout": 0.0, "n_embd": 16,
            "context_length": 10, "prefix_len": 4, "raw_token_prefix": True,
            "prefix_eos_token_id": 0, "prefix_pad_token_id": 1, "vocab_size": vq_vocab,
            "predict_level0": False, "query_level0": True, "l0_autoregressive": True,
            "attn_pattern": "block_diagonal", "use_positional_encoding": True, "use_level_encoding": True,
            "use_rope": True, "rope_base": 10000, "use_qk_norm": True, "use_flex_attention": False,
            "post_upsample_conv": {"enabled": True, "kernel_size": 3},
            "tie_heads_to_codebook": False,
        })
        gen = NextConceptTransformer(vqvae_local=vqvae, config=mcfg).eval()
        with torch.no_grad():
            # Give conv non-zero weights so any accidental conv at level 0 would leak future tokens.
            torch.nn.init.normal_(gen.post_upsample_convs[0].weight, std=0.5)
            x1 = torch.randn(1, 4 + 9, 16)
            x2 = x1.clone()
            x2[:, 4 + 1, :] += 10.0  # mutate level-0 pos 1 (future relative to pos 0)
            out1 = gen(x1)
            out2 = gen(x2)
        self.assertLess((out1[:, 0, :] - out2[:, 0, :]).abs().max().item(), 1e-5)

    def test_extract_answer_handles_truncated_answer_and_think_tags(self):
        from scripts.eval_thai_code import _extract_answer
        txt = "<|think|>วิเคราะห์โจทย์ภาษาไทย<|/think|>\n<|answer|>\ndef f(x):\n    return x * 2"
        ans = _extract_answer(txt)
        self.assertNotIn("<|think|>", ans)
        self.assertTrue(ans.startswith("def f(x):"))
        txt2 = "<|think|>คิด<|/think|>\ndef g():\n    return 1"
        ans2 = _extract_answer(txt2)
        self.assertNotIn("<|think|>", ans2)
        self.assertTrue(ans2.startswith("def g():"))

    def test_generator_decode_preserves_think_and_answer_tags(self):
        from types import SimpleNamespace
        from utils.generation import Generator
        special = {"eos_token": "<|endoftext|>", "pad_token": "<|pad|>", **THINK_SPECIAL_TOKENS}
        vocab = {i: tok.encode("utf-8") for i, tok in enumerate(special.values())}
        vocab[len(vocab)] = "สวัสดี".encode("utf-8")
        tok = BPETokenizer(vocab, [], special_tokens=special, pretokenize_pattern=THAI_CODE_PRETOKENIZE_PATTERN)
        fake = Generator.__new__(Generator)
        fake.tokenizer = SimpleNamespace(pre_tokenizer=tok)
        fake.eos = tok.eos_token_id
        fake.pad = tok.pad_token_id
        fake.cut_at_eos = True
        fake.preserve_special_tags = True
        ids = [
            tok.special_token_ids["<|think|>"],
            len(vocab) - 1,
            tok.special_token_ids["<|/think|>"],
            tok.special_token_ids["<|answer|>"],
            len(vocab) - 1,
            tok.special_token_ids["<|/answer|>"],
            tok.eos_token_id,
            len(vocab) - 1,
        ]
        decoded = fake.decode(ids)
        self.assertEqual(decoded, "<|think|>สวัสดี<|/think|><|answer|>สวัสดี<|/answer|>")

    def test_token_unigram_excludes_pad_and_polish_boosts_special_tags(self):
        from utils.train_utils import compute_token_unigram
        from scripts.polish_vqvae_sft import build_special_tag_weights
        data = torch.tensor([1, 1, 1, 1, 2, 3, 4], dtype=torch.long)
        u = compute_token_unigram(data, 10, ignore_ids=(1,))
        self.assertEqual(u[1].item(), 0.0)
        self.assertAlmostEqual(u.sum().item(), 1.0, places=5)
        self.assertAlmostEqual(u[2].item(), 1.0 / 3.0, places=5)

        special = {"eos_token": "<|endoftext|>", "pad_token": "<|pad|>", **THINK_SPECIAL_TOKENS}
        vocab = {i: tok.encode("utf-8") for i, tok in enumerate(special.values())}
        vocab[len(vocab)] = b"hello"
        tok = BPETokenizer(vocab, [], special_tokens=special, pretokenize_pattern=THAI_CODE_PRETOKENIZE_PATTERN)
        w, boosted = build_special_tag_weights(tok, len(vocab), 10.0, torch.device("cpu"))
        self.assertEqual(w[tok.pad_token_id].item(), 1.0)
        self.assertEqual(w[tok.special_token_ids["<|think|>"]].item(), 10.0)
        self.assertEqual(w[tok.special_token_ids["<|/think|>"]].item(), 10.0)
        self.assertEqual(w[tok.special_token_ids["<|answer|>"]].item(), 10.0)
        self.assertEqual(w[tok.special_token_ids["<|/answer|>"]].item(), 10.0)
        self.assertEqual(w[len(vocab) - 1].item(), 1.0)
        self.assertGreaterEqual(len(boosted), 4)

    def test_prepare_sft_local_repeat_has_no_train_val_leakage(self):
        import json, pickle, subprocess, sys, tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            tok_dir = td / "tok"
            tok_dir.mkdir()
            special = {"eos_token": "<|endoftext|>", "pad_token": "<|pad|>", **THINK_SPECIAL_TOKENS}
            vocab = {i: s.encode("utf-8") for i, s in enumerate(special.values())}
            for w in ("hello", "world", "def", "a", "b", " ", "\n", "return", "คิด", "คำตอบ"):
                if w.encode("utf-8") not in vocab.values():
                    vocab[len(vocab)] = w.encode("utf-8")
            # Ensure all single bytes exist for clean fallback encoding.
            existing = set(vocab.values())
            for byte_val in range(256):
                bv = bytes([byte_val])
                if bv not in existing:
                    vocab[len(vocab)] = bv
                    existing.add(bv)
            (tok_dir / f"bpe_vocab_{len(vocab)}.pickle").write_bytes(pickle.dumps(vocab))
            (tok_dir / f"bpe_merges_{len(vocab)}.pickle").write_bytes(pickle.dumps([]))
            (tok_dir / "meta.json").write_text(json.dumps({
                "pretokenizer": "thai_code_v2",
                "special_tokens": special,
                "vocab_size": len(vocab),
            }), encoding="utf-8")

            base_jsonl = td / "base.jsonl"
            base_rows = [{"prompt": f"base_{i}", "think": "คิด", "answer": f"ans_{i}"} for i in range(10)]
            base_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in base_rows), encoding="utf-8")

            local_jsonl = td / "local.jsonl"
            local_rows = [{"prompt": f"local_{i}", "think": "คิด", "answer": f"def f{i}(): return {i}"} for i in range(10)]
            local_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in local_rows), encoding="utf-8")

            out_dir = td / "sft_out"
            subprocess.run([
                sys.executable, "scripts/prepare_sft_data.py",
                "--input-jsonl", str(base_jsonl),
                "--thai-code-local-jsonl", str(local_jsonl),
                "--local-code-repeat", "5",
                "--tokenizer-dir", str(tok_dir),
                "--vocab-size", str(len(vocab)),
                "--out-dir", str(out_dir),
                "--prefix-len", "32",
                "--target-len", "64",
                "--val-ratio", "0.2",
            ], check=True, capture_output=True, text=True)

            meta = json.loads((out_dir / "sft_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["local_thai_code_unique"], 10)
            self.assertEqual(meta["local_thai_code_val_samples"], 2)
            self.assertEqual(meta["local_thai_code_samples"], 8 * 5)

            tr = torch.load(out_dir / "train_pairs.pt", weights_only=True)["prefix_ids"]
            va = torch.load(out_dir / "val_pairs.pt", weights_only=True)["prefix_ids"]
            tr_set = {tuple(row.tolist()) for row in tr}
            va_set = {tuple(row.tolist()) for row in va}
            self.assertEqual(len(tr_set & va_set), 0)

    def test_polish_candidate_drift_guard(self):
        from scripts.polish_vqvae_sft import is_better_polish_candidate

        before = {"special_tags_exact": 0, "probe_token_accuracy": 0.79, "val_ce": 0.36}
        tags_ok_drifted = {"special_tags_exact": 4, "probe_token_accuracy": 0.97, "val_ce": 0.80}
        tags_ok_clean = {"special_tags_exact": 4, "probe_token_accuracy": 0.95, "val_ce": 0.38}
        tags_ok_better_clean = {"special_tags_exact": 4, "probe_token_accuracy": 0.98, "val_ce": 0.39}
        tags_ok_best_but_drifted = {"special_tags_exact": 4, "probe_token_accuracy": 1.00, "val_ce": 0.70}

        # Escape 0/4 even if drifted.
        self.assertTrue(is_better_polish_candidate(tags_ok_drifted, before, 0.36, 0.15))
        # Prefer clean 4/4 over drifted 4/4 even with slightly lower probe_acc.
        self.assertTrue(is_better_polish_candidate(tags_ok_clean, tags_ok_drifted, 0.36, 0.15))
        # Reject drifted candidate against clean best.
        self.assertFalse(is_better_polish_candidate(tags_ok_best_but_drifted, tags_ok_clean, 0.36, 0.15))
        # Accept higher probe_acc within drift guard.
        self.assertTrue(is_better_polish_candidate(tags_ok_better_clean, tags_ok_clean, 0.36, 0.15))

    def test_syntax_aware_adjacency_penalty_and_python_def_filter(self):
        from types import SimpleNamespace
        from utils.generation import build_adjacency_exempt_mask, make_token_picker
        from scripts.polish_vqvae_sft import build_special_tag_weights
        from scripts.prepare_sft_data import _is_valid_python_def

        # Exempt whitespace & brackets, penalize repeated operators/identifiers.
        vocab = {0: b"<|endoftext|>", 1: b"<|pad|>", 2: b"    ", 3: b")", 4: b"==", 5: b"word"}
        fake_tok = SimpleNamespace(vocab=vocab, eos_token_id=0, pad_token_id=1)
        mask = build_adjacency_exempt_mask(fake_tok, 6, torch.device("cpu"), torch.float32)
        self.assertEqual(mask[0].item(), 0.0)
        self.assertEqual(mask[1].item(), 0.0)
        self.assertEqual(mask[2].item(), 0.0)
        self.assertEqual(mask[3].item(), 0.0)
        self.assertEqual(mask[4].item(), 1.0)
        self.assertEqual(mask[5].item(), 1.0)

        picker = make_token_picker(0.0, 0.0, [2.0, 2, 0.5], None, adjacency_exempt_mask=mask)
        # Position 0 strongly prefers token 4 (`==`); position 1 slightly prefers 4 over 5.
        logits = torch.zeros(1, 2, 6)
        logits[0, 0, 4] = 5.0
        logits[0, 1, 4] = 1.0
        logits[0, 1, 5] = 0.5
        picked = picker(logits)[0].tolist()
        self.assertEqual(picked, [4, 5])  # `==` penalized from 1.0 -> -1.0, so 5 wins!

        # Exempt `)` keeps `))` intact.
        logits2 = torch.zeros(1, 2, 6)
        logits2[0, 0, 3] = 5.0
        logits2[0, 1, 3] = 1.0
        logits2[0, 1, 5] = 0.0
        self.assertEqual(picker(logits2)[0].tolist(), [3, 3])

        # Think-specific boosts work cleanly.
        special = {"eos_token": "<|endoftext|>", "pad_token": "<|pad|>", **THINK_SPECIAL_TOKENS}
        sv = {i: tok.encode("utf-8") for i, tok in enumerate(special.values())}
        sv[len(sv)] = b"x"
        btok = BPETokenizer(sv, [], special_tokens=special, pretokenize_pattern=THAI_CODE_PRETOKENIZE_PATTERN)
        w, _ = build_special_tag_weights(btok, len(sv), 6.0, torch.device("cpu"), pad_weight=0.05, think_start_boost=24.0, think_end_boost=16.0)
        self.assertAlmostEqual(w[btok.special_token_ids["<|think|>"]].item(), 24.0)
        self.assertAlmostEqual(w[btok.special_token_ids["<|/think|>"]].item(), 16.0)
        self.assertAlmostEqual(w[btok.special_token_ids["<|answer|>"]].item(), 6.0)
        self.assertAlmostEqual(w[btok.pad_token_id].item(), 0.05)

        # Python def AST filter accepts valid def, rejects scripts & SyntaxError.
        self.assertTrue(_is_valid_python_def("```python\ndef add(a, b):\n    return a + b\n```"))
        self.assertFalse(_is_valid_python_def("```python\nprint(1 + 2)\n```"))
        self.assertFalse(_is_valid_python_def("```python\ndef bad(:\n    return 1\n```"))

    def test_pad_aware_content_loss_and_causal_token_refiner(self):
        from models.refiner import CausalTokenRefiner
        from scripts.train_generator import build_per_level_content_weights
        from scripts.train_token_refiner import corrupt_prev_tokens

        # Pad-aware content weights: active/EOS spans = 1.0, pure-pad spans = 0.15.
        target_x = torch.tensor([[5, 6, 7, 0, 1, 1, 1, 1]], dtype=torch.long)
        slices = [(0, 0, 2, 16), (1, 2, 6, 16)]
        ws = build_per_level_content_weights(target_x, 1, slices, 0.15, torch.device("cpu"), torch.float32)
        self.assertTrue(torch.allclose(ws[0], torch.tensor([[1.0, 0.15]]), atol=1e-6))
        self.assertTrue(torch.allclose(ws[1], torch.tensor([[1.0, 1.0, 0.15, 0.15]]), atol=1e-6))

        # CausalTokenRefiner: exact identity at init, zero future leakage, and parallel/causal shapes.
        wte = torch.nn.Embedding(32, 16)
        out_head = torch.nn.Linear(16, 32, bias=False)
        ref = CausalTokenRefiner(hidden_dim=16, d_model=16, n_layer=2, n_head=2, context_length=12, dropout=0.0).eval()
        dec_h = torch.randn(2, 8, 16)
        base_logits = out_head(dec_h)
        ids = torch.randint(0, 32, (2, 8))
        out0 = ref(dec_h, base_logits, ids, wte, out_head, has_bos=False)
        self.assertTrue(torch.allclose(out0, base_logits, atol=1e-6))

        # Activate residual and check strict causality (mutating token at pos 5 cannot affect pos <= 5).
        with torch.no_grad():
            torch.nn.init.normal_(ref.out_proj.weight, std=0.2)
            ref.gate.fill_(1.0)
        ids2 = ids.clone()
        ids2[:, 5] = (ids2[:, 5] + 1) % 32
        r1 = ref(dec_h, base_logits, ids, wte, out_head, has_bos=False)
        r2 = ref(dec_h, base_logits, ids2, wte, out_head, has_bos=False)
        self.assertTrue(torch.allclose(r1[:, :6, :], r2[:, :6, :], atol=1e-5))
        self.assertGreater((r1[:, 6:, :] - r2[:, 6:, :]).abs().max().item(), 1e-4)

        # Parallel & causal inference shapes + duplicate corruption helper.
        p_logits = ref.refine_parallel(dec_h, base_logits, wte, out_head)
        self.assertEqual(p_logits.shape, base_logits.shape)
        c_ids = ref.refine_causal(dec_h, base_logits, wte, out_head)
        self.assertEqual(c_ids.shape, (2, 8))
        noisy = corrupt_prev_tokens(ids, 32, p_dup=1.0, p_rand=0.0)
        self.assertTrue(torch.equal(noisy[:, :-1], ids[:, 1:]))

    def test_prompt_copy_refiner_learns_copy_and_handles_all_pad(self):
        from models.refiner import CausalTokenRefiner

        torch.manual_seed(7)
        V, D, T, P = 32, 16, 4, 6
        wte = torch.nn.Embedding(V, D)
        out_head = torch.nn.Linear(D, V, bias=False)
        ref = CausalTokenRefiner(
            hidden_dim=D, d_model=16, n_layer=1, n_head=2,
            context_length=8, dropout=0.0, use_prefix_copy=True, prefix_context_length=8,
        )
        cfg = ref.get_config()
        self.assertTrue(cfg["use_prefix_copy"])
        self.assertEqual(cfg["prefix_context_length"], 8)

        dec_h = torch.zeros(2, T, D)
        # Base codec strongly predicts wrong token 0 everywhere.
        base_logits = torch.full((2, T, V), -4.0)
        base_logits[:, :, 0] = 4.0
        prev_ids = torch.zeros(2, T, dtype=torch.long)

        # Prefix contains unseen target tokens 25 and 27 at different positions.
        pfx = torch.tensor([[10, 25, 1, 1, 1, 1], [10, 11, 27, 1, 1, 1]], dtype=torch.long)
        pm = pfx == 1
        gold = torch.tensor([[25, 25, 25, 25], [27, 27, 27, 27]], dtype=torch.long)

        opt = torch.optim.AdamW(list(ref.parameters()), lr=2e-2)
        for _ in range(40):
            opt.zero_grad()
            logits = ref(dec_h, base_logits, prev_ids, wte, out_head, prefix_ids=pfx, prefix_pad_mask=pm)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, V), gold.reshape(-1))
            loss.backward()
            opt.step()

        ref.eval()
        p_out = ref.refine_parallel(dec_h, base_logits, wte, out_head, base_tokens=prev_ids, prefix_ids=pfx, prefix_pad_mask=pm)
        c_out = ref.refine_causal(dec_h, base_logits, wte, out_head, prefix_ids=pfx, prefix_pad_mask=pm)
        self.assertTrue(torch.equal(p_out.argmax(dim=-1), gold))
        self.assertTrue(torch.equal(c_out, gold))

        # All-pad prefix row must stay finite (zero NaNs).
        all_pad_pm = torch.ones_like(pm)
        safe_out = ref.refine_parallel(dec_h, base_logits, wte, out_head, base_tokens=prev_ids, prefix_ids=pfx, prefix_pad_mask=all_pad_pm)
        self.assertTrue(torch.isfinite(safe_out).all())

    def test_knn_corruption_residual_recompute_and_mixed_refiner_corruption(self):
        from scripts.train_generator import (
            build_codebook_knn_tables,
            corrupt_input_codes,
            recompute_residual_targets,
        )
        from scripts.train_token_refiner import corrupt_latent_mixed

        torch.manual_seed(11)
        vqvae, _, _ = _make_tiny_vqvae_and_gen(query_level0=True, prefix_len=2)
        vq = vqvae.vq
        x = torch.randint(0, vqvae.in_vocab_size, (2, vq.levels[-1]))
        idx = vqvae.encode(x)

        # 1. kNN tables exclude self and have valid range [0, V).
        tables = build_codebook_knn_tables(vq, k=4)
        self.assertEqual(len(tables), len(vq.levels))
        for lvl_i, tbl in enumerate(tables):
            v = vq.embeddings[lvl_i].weight.size(0)
            self.assertEqual(tbl.shape, (v, min(4, v - 1)))
            self.assertFalse((tbl == torch.arange(v).unsqueeze(1)).any())

        # 2. corrupt_input_codes with kNN and per-level rates skips level 0 and only picks kNN neighbors.
        l0_len = int(vq.levels[0])
        level_rates = [0.0] + [1.0] * (len(vq.levels) - 1)
        idx_knn = corrupt_input_codes(
            idx, vq.vqvae_vocab_sizes, vq.levels, max_rate=0.0,
            skip_level0=True, knn_tables=tables, level_rates=level_rates,
        )
        self.assertTrue(torch.equal(idx_knn[:, :l0_len], idx[:, :l0_len]))
        self.assertEqual(idx_knn.shape, idx.shape)

        # 3. recompute_residual_targets produces valid code indices and preserves level 0.
        z_pre = vqvae._encode_pre_quant(x)
        new_tgt = recompute_residual_targets(vq, z_pre, idx_knn)
        self.assertEqual(new_tgt.shape, idx.shape)
        self.assertTrue(torch.equal(new_tgt[:, :l0_len], idx_knn[:, :l0_len]))
        offset = 0
        for lvl_len, vs in zip(vq.levels, vq.vqvae_vocab_sizes):
            end = offset + int(lvl_len)
            self.assertTrue(((new_tgt[:, offset:end] >= 0) & (new_tgt[:, offset:end] < int(vs))).all())
            offset = end

        # 4. Mixed refiner corruption covers all 3 modes cleanly.
        z_q, *_ = vq(z_pre)
        for m, expected_prefix in ((0, "drop@"), (1, "knn_swap"), (2, "noise_swap")):
            zm, label = corrupt_latent_mixed(
                vqvae, x, z_q, knn_tables=tables, knn_swap_prob=0.5, mode_pick=m,
            )
            self.assertEqual(zm.shape, z_q.shape)
            self.assertTrue(torch.isfinite(zm).all())
            self.assertTrue(label.startswith(expected_prefix), f"expected {expected_prefix}, got {label}")

    def test_per_level_temperature_and_code_guards_and_rerank(self):
        import json
        from types import SimpleNamespace
        from utils.code_guards import (
            mask_forbidden_code_tags,
            guard_eos_with_ast,
            repair_python_identifiers,
            extract_prompt_doctests,
            rerank_code_candidates,
        )

        # 1. Per-level temperature validation on generate().
        _, model, _ = _make_tiny_vqvae_and_gen(query_level0=True, prefix_len=2)
        model.eval()
        pfx = torch.zeros(1, model.prefix_len, dtype=torch.long)
        with self.assertRaises(ValueError):
            model.generate(None, pfx, temperature=[1.0] * (len(model.levels) + 1))
        # Valid schedule: stochastic coarse levels -> greedy (0.0) fine levels.
        temps = [1.0] + [0.0] * (len(model.levels) - 1)
        out = model.generate(None, pfx, temperature=temps, top_k=0, top_p=1.0)
        self.assertEqual(out.shape[0], 1)

        # 2. Guard A: mask forbidden structural tags (leave EOS untouched).
        fake_tok = SimpleNamespace(
            vocab={0: b"<|endoftext|>", 1: b"<|pad|>", 2: b"<|think|>", 3: b"<|/think|>", 4: b"def"},
            special_token_ids={"eos_token": 0, "pad_token": 1, "think_start": 2, "think_end": 3},
        )
        lg = torch.zeros(1, 2, 5)
        masked = mask_forbidden_code_tags(lg, fake_tok)
        self.assertTrue(torch.isneginf(masked[..., 2]).all())
        self.assertTrue(torch.isneginf(masked[..., 3]).all())
        self.assertTrue(torch.isfinite(masked[..., 0]).all())
        self.assertTrue(torch.isfinite(masked[..., 4]).all())

        # Multi-EOS selector picks the earliest EOS cut point whose Python AST parses (skipping spurious early EOS).
        from utils.code_guards import select_valid_eos_prefix
        toks_multi = torch.tensor([[4, 0, 4, 4, 0]])
        dec_map = {
            (4,): "def f(",
            (4, 0, 4, 4): "def f():\n    return 1\n",
        }
        picked = select_valid_eos_prefix(toks_multi, eos_id=0, decode_fn=lambda ids: dec_map.get(tuple(ids), ""))
        self.assertEqual(picked[0], "def f():\n    return 1\n")
        lg_multi = torch.zeros(1, 5, 5)
        lg_multi[0, 1, 4] = 8.0
        guarded = guard_eos_with_ast(lg_multi, toks_multi, eos_id=0, decode_fn=lambda ids: dec_map.get(tuple(ids), ""))
        self.assertEqual(int(guarded[0, 1].item()), 4)
        self.assertEqual(int(guarded[0, 4].item()), 0)

        # 3. Guard B: AST repair safety on ALL 164 HumanEval-TH reference solutions (0 modified!).
        with open("eval_data/humaneval_th/humaneval_th.jsonl", encoding="utf-8") as fh:
            he_rows = [json.loads(l) for l in fh if l.strip()]
        modified = []
        for r in he_rows:
            ref_code = r["prompt"] + r["canonical_solution"]
            repaired, fixes = repair_python_identifiers(ref_code, prompt=r["prompt"], entry_point=r["entry_point"])
            if repaired != ref_code or fixes:
                modified.append((r["id"], fixes))
        self.assertEqual(modified, [], f"Guard B modified valid HumanEval-TH refs: {modified[:5]}")

        # Guard B recovers single-def wrong entry_point and 1-to-1 undefined/unused local rename.
        bad_code = "def wrong_name(xs):\n    totl = 0\n    for x in xs:\n        total += x\n    return total\n"
        fixed_code, fixes = repair_python_identifiers(bad_code, entry_point="sum_list")
        self.assertIn("def sum_list(xs):", fixed_code)
        self.assertIn("total = 0", fixed_code)
        self.assertTrue(any("rename_def" in f for f in fixes))
        self.assertTrue(any("rename_var" in f for f in fixes))

        # 4. rerank@8 picks the candidate passing prompt >>> doctests (no hidden tests).
        prompt = 'def double(x):\n    """\n    >>> double(2)\n    4\n    >>> double(5)\n    10\n    """\n'
        cands = [
            "def double(x): return x +",            # syntax error
            "def dbl(x): return x * 2",             # wrong entry_point
            "def double(x): return x + 1",          # parses + entry_point, fails doctests
            "def double(x): return x * 2",          # passes all doctests
        ]
        self.assertEqual(len(extract_prompt_doctests(prompt)), 2)
        idx, best, meta = rerank_code_candidates(cands, prompt=prompt, entry_point="double", logprobs=[-1.0, -0.5, -0.1, -2.0])
        self.assertEqual(idx, 3)
        self.assertEqual(best, cands[3])
        self.assertEqual(meta["doctests"], (2, 2))

    def test_prompt_copy_refiner_principled_upgrade(self):
        from types import SimpleNamespace
        from models.refiner import CausalTokenRefiner, build_ascii_ident_token_mask
        from scripts.train_token_refiner import corrupt_latent, compute_refiner_copy_loss

        # 1. build_ascii_ident_token_mask accepts ASCII identifiers, rejects punctuation/Thai/special tags.
        fake_tok = SimpleNamespace(
            vocab={
                0: b"<|endoftext|>",
                1: b"<|pad|>",
                2: b"<|think|>",
                3: b" foo",
                4: b"is_even",
                5: b" _tmp2",
                6: b"(",
                7: b"==",
                8: "สวัสดี".encode("utf-8"),
                9: b"123",
                10: b"bar",
            },
            special_token_ids={"eos_token": 0, "pad_token": 1, "think_start": 2},
        )
        imask = build_ascii_ident_token_mask(fake_tok, vocab_size=16)
        self.assertEqual(imask.dtype, torch.bool)
        self.assertEqual(imask.shape, (16,))
        for idx in (3, 4, 5, 10):
            self.assertTrue(bool(imask[idx].item()), f"expected id {idx} to be ascii_ident")
        for idx in (0, 1, 2, 6, 7, 8, 9, 11):
            self.assertFalse(bool(imask[idx].item()), f"expected id {idx} to be excluded from ascii_ident")

        # 2. corrupt_latent preserves shape/finiteness and perturbs values when enabled.
        torch.manual_seed(0)
        z = torch.randn(2, 6, 8)
        self.assertTrue(torch.equal(corrupt_latent(z, noise_std=0.0, swap_prob=0.0), z))
        zn = corrupt_latent(z, noise_std=0.2, swap_prob=0.3)
        self.assertEqual(zn.shape, z.shape)
        self.assertTrue(torch.isfinite(zn).all())
        self.assertGreater((zn - z).abs().max().item(), 1e-3)

        # 3. ident_token_mask blocks non-ident prefix tokens; conf_threshold preserves confident base logits.
        V, D, T = 16, 8, 4
        wte = torch.nn.Embedding(V, D)
        out_head = torch.nn.Linear(D, V, bias=False)
        ref = CausalTokenRefiner(
            hidden_dim=D, d_model=8, n_layer=1, n_head=2,
            context_length=8, dropout=0.0, use_prefix_copy=True, prefix_context_length=8,
        )
        dec_h = torch.randn(2, T, D)
        base_logits = torch.full((2, T, V), -4.0)
        base_logits[:, :, 0] = 4.0  # confident on pos 0..T-1 (prob ~0.995)
        base_logits[:, 1, :] = 0.0  # uncertain on pos 1 (prob = 1/V)
        prev_ids = base_logits.argmax(dim=-1)
        # Row 0 has only non-ident tokens (6='(', 8='สวัสดี', 2='<|think|>') -> ptr_valid must be all False!
        # Row 1 has both non-ident (6) and ident (3, 10).
        pfx = torch.tensor([[6, 8, 2, 1], [6, 3, 10, 1]], dtype=torch.long)
        pm = pfx == 1
        out_gated, aux = ref(
            dec_h, base_logits, prev_ids, wte, out_head,
            prefix_ids=pfx, prefix_pad_mask=pm,
            ident_token_mask=imask, return_aux=True, conf_threshold=0.8,
        )
        self.assertIsNotNone(aux)
        self.assertTrue(torch.isfinite(out_gated).all())
        self.assertFalse(aux["ptr_valid"][0].any())
        self.assertTrue(torch.equal(aux["ptr_valid"][1], torch.tensor([False, True, True, False])))
        self.assertTrue(torch.equal(aux["p_copy"][0], torch.zeros_like(aux["p_copy"][0])))
        # Confident positions (0, 2, 3) must equal raw base_logits verbatim.
        for pos in (0, 2, 3):
            self.assertTrue(torch.equal(out_gated[:, pos, :], base_logits[:, pos, :]))

        # 4. 3-part principled loss produces finite scalar and gradients on copy/pointer/gate projections.
        gold = torch.tensor([[0, 3, 0, 0], [0, 10, 0, 0]], dtype=torch.long)
        ce_w = torch.ones(V)
        out_train, aux_train = ref(
            dec_h, base_logits, prev_ids, wte, out_head,
            prefix_ids=pfx, prefix_pad_mask=pm,
            ident_token_mask=imask, return_aux=True, conf_threshold=0.0,
        )
        loss = compute_refiner_copy_loss(
            out_train, base_logits, gold, aux_train, ce_w,
            pad_id=1, err_ce_weight=4.0, keep_kl_weight=2.0, copy_loss_weight=1.0,
        )
        self.assertTrue(torch.isfinite(loss).all())
        ref.zero_grad()
        loss.backward()
        for name in ("ptr_q", "ptr_k", "copy_gate_proj"):
            proj = getattr(ref, name)
            self.assertIsNotNone(proj.weight.grad, f"missing grad on {name}")
            self.assertGreater(proj.weight.grad.abs().sum().item(), 0.0, f"zero grad on {name}")

    def test_two_stage_think_as_prefix_zero_leakage_and_helpers(self):
        import json, pickle, subprocess, sys, tempfile
        from pathlib import Path
        from scripts.prepare_sft_data import pack_think_prefix_ids
        from scripts.generate_two_stage import extract_answer_body, extract_think_body, format_combined_output

        # pack_think_prefix_ids always preserves prompt_ids and think_close_ids.
        packed = pack_think_prefix_ids([10, 11], [2], [99] * 50, [3], prefix_len=10)
        self.assertEqual(len(packed), 10)
        self.assertEqual(packed[:3], [10, 11, 2])
        self.assertEqual(packed[-1], 3)

        self.assertEqual(extract_think_body("<|think|>\nคิดภาษาไทย\n<|/think|>"), "คิดภาษาไทย")
        self.assertEqual(extract_answer_body("<|answer|>\ndef f(): return 1\n<|/answer|>"), "def f(): return 1")
        st = {"think_start": "<|think|>", "think_end": "<|/think|>", "answer_start": "<|answer|>", "answer_end": "<|/answer|>"}
        comb = format_combined_output("คิด", "def f(): pass", st, "two_stage")
        self.assertIn("<|think|>\nคิด\n<|/think|>\n<|answer|>\ndef f(): pass\n<|/answer|>", comb)
        dir_out = format_combined_output("คิด", "def f(): pass", st, "direct")
        self.assertNotIn("<|think|>", dir_out)

        # Problem-level split guarantees a problem's Think pass and Answer pass never split across train & val.
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            tok_dir = td / "tok"
            tok_dir.mkdir()
            special = {"eos_token": "<|endoftext|>", "pad_token": "<|pad|>", **THINK_SPECIAL_TOKENS}
            vocab = {i: s.encode("utf-8") for i, s in enumerate(special.values())}
            existing = set(vocab.values())
            for b in range(256):
                if bytes([b]) not in existing:
                    vocab[len(vocab)] = bytes([b])
            (tok_dir / f"bpe_vocab_{len(vocab)}.pickle").write_bytes(pickle.dumps(vocab))
            (tok_dir / f"bpe_merges_{len(vocab)}.pickle").write_bytes(pickle.dumps([]))
            (tok_dir / "meta.json").write_text(json.dumps({
                "pretokenizer": "thai_code_v2",
                "special_tokens": special,
                "vocab_size": len(vocab),
            }), encoding="utf-8")

            src = td / "src.jsonl"
            rows = [
                {"prompt": f"prob_{i}", "think": f"คิด_{i}", "answer": f"ans_{i}"}
                for i in range(8)
            ] + [
                {"prompt": f"direct_{i}", "think": "", "answer": f"d_{i}"}
                for i in range(2)
            ]
            src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
            out_dir = td / "out"
            subprocess.run([
                sys.executable, "scripts/prepare_sft_data.py",
                "--input-jsonl", str(src),
                "--tokenizer-dir", str(tok_dir),
                "--vocab-size", str(len(vocab)),
                "--out-dir", str(out_dir),
                "--prefix-len", "64", "--target-len", "64",
                "--val-ratio", "0.2", "--two-stage",
            ], check=True, capture_output=True, text=True)

            meta = json.loads((out_dir / "sft_meta.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["two_stage"])
            self.assertEqual(meta["stage_counts"], {"think": 8, "answer": 8, "direct": 2})

            # Verify no problem ID appears in both train and val prompts!
            val_prompts = pickle.loads((out_dir / "test_prompts.pickle").read_bytes())
            val_probs = {f"prob_{i}" for i in range(8) if any(f"prob_{i}" in p for p in val_prompts)}
            tr_ids = torch.load(out_dir / "train_pairs.pt", weights_only=True)["prefix_ids"]
            # Check val has BOTH think & answer rows for every held-out `prob_i`!
            for pid in val_probs:
                matching = [p for p in val_prompts if pid in p]
                self.assertEqual(len(matching), 2, f"Expected both Think & Answer passes in val for {pid}, got {matching}")
            self.assertGreater(len(tr_ids), 0)


    def test_early_exit_is_not_a_pass(self):
        from scripts.eval_thai_code import _run_python_asserts, run_partial_asserts
        wrong = "def add(a, b):\n    return a - b\n\nif __name__ == '__main__':\n    import sys\n    sys.exit(0)\n"
        ok, reason = _run_python_asserts(wrong, "assert add(1, 2) == 3")
        self.assertFalse(ok, reason)
        right = "def add(a, b):\n    return a + b\n"
        self.assertEqual(_run_python_asserts(right, "assert add(1, 2) == 3"), (True, "ok"))
        fake = "def add(a, b):\n    return a - b\nprint('__NCM_PASS__=2/2|', flush=True)\nimport os\nos._exit(0)\n"
        self.assertEqual(run_partial_asserts(fake, "assert add(1, 2) == 3\nassert add(2, 2) == 4")[0], 0)

    def test_prompt_doctests_run_isolated(self):
        from utils.code_guards import count_prompt_doctests_passed
        prompt = 'def f(x):\n    """\n    >>> f(1)\n    2\n    >>> f(2)\n    3\n    """\n'
        self.assertEqual(count_prompt_doctests_passed("def f(x):\n    return x + 1\n", prompt, "f"), (2, 2))
        # exit() and an endless loop in candidate code must neither kill nor hang the evaluation
        self.assertEqual(count_prompt_doctests_passed("def f(x):\n    return x + 1\nexit()\n", prompt, "f"), (0, 2))
        self.assertEqual(count_prompt_doctests_passed("def f(x):\n    while True:\n        pass\n", prompt, "f",
                                                      timeout_s=1.0), (0, 2))

    def test_save_checkpoint_replaces_atomically(self):
        import tempfile
        from utils.train_utils import load_checkpoint, save_checkpoint
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "best.pt"
            m = torch.nn.Linear(2, 2)
            save_checkpoint(path, m, step=3)
            save_checkpoint(path, m, step=4)
            self.assertEqual(sorted(x.name for x in Path(d).iterdir()), ["best.pt"])
            self.assertEqual(torch.load(path, weights_only=False)["step"], 4)

    def test_script_guard(self):
        from types import SimpleNamespace
        from utils.code_guards import apply_script_guard, python_literal_byte_mask, thai_token_mask
        pieces = ["def f(x):\n", "    if x:\n", "        return ", "\"", "ก", "\"", "\n", "    return ", "ข",
                  "y", "\n", "    for i in x:\n", "        pass  # ", "ค", "\n", "x"]
        vocab = {i: t.encode() for i, t in enumerate(pieces)}
        vocab[len(vocab)] = "ก".encode()[:2]  # lead bytes of a Thai char only
        tok = SimpleNamespace(vocab=vocab)
        V = len(vocab)
        mask = thai_token_mask(tok, V)
        self.assertEqual([i for i in range(V) if mask[i]], [4, 8, 13, V - 1])

        L = len(pieces)
        logits = torch.zeros(1, L, V)
        logits[0, torch.arange(L), torch.arange(L)] = 2.0  # the draft is the pieces in order
        logits[0, 8, 9] = 1.0                              # second choice at the Thai-in-code slot
        out = apply_script_guard(logits, tok, mask).argmax(-1)[0].tolist()
        self.assertEqual(out[8], 9)                        # Thai after `return` is code: masked
        self.assertEqual((out[4], out[13]), (4, 13))       # Thai in a string and a comment stays
        self.assertEqual(out[:8] + out[9:], list(range(8)) + list(range(9, L)))

        prose = torch.zeros(1, 3, V)
        prose[0, :, 8] = 2.0  # no Python lines: guard off
        self.assertTrue(torch.equal(apply_script_guard(prose, tok, mask), prose))

        # a window that starts inside a docstring: the closing quotes must not open a string
        data = "ข้อความ\n    \"\"\"\n    if x:\n        return 1\n    for i in x:\n        pass\n".encode()
        lit = python_literal_byte_mask(data)
        self.assertTrue(all(lit[: data.index(b'\"\"\"') + 3]))
        self.assertFalse(any(lit[data.index(b"if x"):]))

    def test_script_guard_keeps_thai_cot(self):
        from utils.code_guards import guard_byte_mask
        code = "def f(x):\n    if x:\n        return ข\n    for i in x:\n        pass\n"
        # 1-stage SFT window: Thai CoT (with a stray quote) then the fenced answer
        data = ("<|think|>คิดว่า \"ต้อง วน x ก่อน<|/think|><|answer|>คำตอบ:\n```python\n" + code
                + "```\nอธิบาย<|/answer|>").encode()
        allowed, lines = guard_byte_mask(data)
        self.assertGreaterEqual(lines, 3)
        ok = lambda s: all(allowed[data.index(s.encode()):data.index(s.encode()) + len(s.encode())])
        for prose in ("คิดว่า", "ต้อง", "คำตอบ", "อธิบาย"):
            self.assertTrue(ok(prose), prose)
        self.assertFalse(any(allowed[data.index("ข".encode()):][:3]))  # Thai after `return` is still code
        # windows cut inside the CoT or inside the code block
        cut = ("ยังคิดอยู่<|/think|><|answer|>" + code + "```\n<|/answer|>").encode()
        allowed, lines = guard_byte_mask(cut)
        self.assertTrue(all(allowed[:cut.index(b"<|/think|>")]))
        self.assertFalse(any(allowed[cut.index("ข".encode()):][:3]))
        # a bare ``` opener cut before its close: the text before it is prose, the code after it is code
        bare = ("<|answer|>คำตอบ:\n```\n" + code).encode()
        allowed, lines = guard_byte_mask(bare)
        self.assertGreaterEqual(lines, 3)
        self.assertTrue(all(allowed[bare.index("คำตอบ".encode()):bare.index(b"```")]))
        self.assertFalse(any(allowed[bare.index("ข".encode()):][:3]))
        # a bare ``` that closes a block the window opened inside of (code lines before it)
        closing = (code + "```\nอธิบายเพิ่มเติม<|/answer|>").encode()
        allowed, _ = guard_byte_mask(closing)
        self.assertFalse(any(allowed[closing.index("ข".encode()):][:3]))
        self.assertTrue(all(allowed[closing.index("อธิบาย".encode()):closing.index(b"<|/answer|>")]))
        # plain .py file: a ``` line inside a docstring is not a fence
        py = ('def g():\n    """\n    ```\n    """\n' + code).encode()
        allowed, _ = guard_byte_mask(py)
        self.assertFalse(any(allowed[py.index("ข".encode()):][:3]))

    def test_script_guard_cot_edge_cases(self):
        from types import SimpleNamespace
        from utils.code_guards import apply_script_guard, guard_byte_mask, thai_token_mask

        def span_ok(data, allowed, s):
            i = data.index(s.encode())
            return all(allowed[i:i + len(s.encode())])

        def span_banned(data, allowed, s):
            i = data.index(s.encode())
            return not any(allowed[i:i + len(s.encode())])

        code = "def f(x):\n    if x:\n        return ข\n    for i in x:\n        pass\n"

        # <|think|> opened and never closed (window ends mid-CoT): all of it is CoT, even code-shaped lines
        data = ("<|think|>ลองคิดก่อน\ndef g(y):\n    if y:\n        return ค\n    for j in y:\n        pass\n").encode()
        allowed, lines = guard_byte_mask(data)
        self.assertEqual(lines, 0)
        self.assertTrue(all(allowed))

        # a code example inside a closed CoT: its Thai stays; Thai in the real answer's code is still banned
        data = ("<|think|>ตัวอย่าง:\ndef g(y):\n    return ค\nแล้วค่อย วน ต่อ<|/think|><|answer|>```python\n" + code
                + "```<|/answer|>").encode()
        allowed, lines = guard_byte_mask(data)
        self.assertGreaterEqual(lines, 3)
        for s in ("ตัวอย่าง", "ค", "แล้วค่อย"):
            self.assertTrue(span_ok(data, allowed, s), s)
        self.assertTrue(span_banned(data, allowed, "ข"))

        # Thai in strings, comments and the docstring of the answer's code is allowed; in names it is not
        body = ('def h(x):\n    """คืนค่าคำทักทาย"""\n    msg = "สวัสดี"  # ทักทาย\n    if x:\n'
                "        return 'ลาก่อน'\n    return ง\n")
        data = ("<|think|>คิดสั้นๆ<|/think|><|answer|>```python\n" + body + "```<|/answer|>").encode()
        allowed, lines = guard_byte_mask(data)
        self.assertGreaterEqual(lines, 3)
        for s in ("คืนค่าคำทักทาย", "สวัสดี", "# ทักทาย", "ลาก่อน"):
            self.assertTrue(span_ok(data, allowed, s), s)
        self.assertTrue(span_banned(data, allowed, "ง"))

        # '#' and an unmatched quote in the CoT must not open a comment/string that swallows the code
        data = ("<|think|>ข้อ #1 ใช้ 'x แบบนี้ \"\"\" ก็ได้<|/think|><|answer|>```python\n" + code
                + "```<|/answer|>").encode()
        allowed, _ = guard_byte_mask(data)
        self.assertTrue(span_banned(data, allowed, "ข\n"))

        # a fenced example inside the CoT (opener mid-line, closer at a line start) must not flip the answer
        data = ("<|think|>ตัวอย่าง ```python\nx = 1\n``` แล้ว<|/think|><|answer|>```python\n" + code
                + "```<|/answer|>").encode()
        allowed, lines = guard_byte_mask(data)
        self.assertGreaterEqual(lines, 3)
        self.assertTrue(span_ok(data, allowed, "ตัวอย่าง"))
        self.assertTrue(span_banned(data, allowed, "ข\n"))

        # window opens mid-answer: a bare closer after code, then a whole new turn (even fence count)
        data = ("    y = x\n    if y:\n        return y\n    return ฉ\n```<|/answer|>\n<|user|>โจทย์<|assistant|>"
                "<|think|>คิด<|/think|><|answer|>```python\n" + code).encode()
        allowed, lines = guard_byte_mask(data)
        self.assertGreaterEqual(lines, 6)
        self.assertTrue(span_banned(data, allowed, "ฉ"))        # code before the closer
        self.assertTrue(span_banned(data, allowed, "ข\n"))      # code of the new answer
        for s in ("โจทย์", "คิด"):
            self.assertTrue(span_ok(data, allowed, s), s)

        # end to end on BPE logits: chat tags are single tokens; only the code slot changes
        pieces = ["<|think|>", "คิด", "<|/think|>", "<|answer|>", "```python\n", "def f(x):\n", "    if x:\n",
                  "        return ", "ข", "\n", "    for i in x:\n", "        pass  # ", "ค", "\n", "```", "<|/answer|>",
                  "y"]
        tok = SimpleNamespace(vocab={i: t.encode() for i, t in enumerate(pieces)})
        V = len(pieces)
        mask = thai_token_mask(tok, V)
        logits = torch.zeros(1, V - 1, V)
        logits[0, torch.arange(V - 1), torch.arange(V - 1)] = 2.0
        logits[0, 8, V - 1] = 1.0  # second choice for the Thai-in-code slot
        out = apply_script_guard(logits, tok, mask).argmax(-1)[0].tolist()
        self.assertEqual(out[8], V - 1)
        self.assertEqual(out[:8] + out[9:], list(range(8)) + list(range(9, V - 1)))  # CoT/comment Thai kept

        # an unclosed CoT window is never guarded
        cot = torch.zeros(1, 3, V)
        cot[0, 0, 0] = cot[0, 1, 1] = cot[0, 2, 5] = 2.0
        self.assertTrue(torch.equal(apply_script_guard(cot, tok, mask), cot))

if __name__ == "__main__":
    unittest.main()
