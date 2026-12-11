"""Regression tests for task-scoped isolation, generation routing, and replay parity.

Covers the four guarantees:
1. Mixed regular + rare mmWave submission keeps every standard-band task's effective
   weights and leaderboard identical to its solo run (shared feedhorn is not dragged
   down by co-submitted long-tail telemetry).
2. Re-splitting the same batch (micro/full/sharded) or shuffling arrival order replays
   idempotently: the original board is returned and the ledger never double-counts.
3. After a rule-generation switch, new batches book under the new generation while a
   late old-generation batch still books under its own generation and stays auditable;
   the active model is never disturbed by old-generation traffic.
4. Replay (including late old-generation replay after a switch) re-ranks with the
   committed checkpoint, so the returned board matches the original exactly.
"""

from __future__ import annotations

import random
import unittest

from feedhorn_pol_rnk.array_ledger.contracts import LedgerConflictError
from feedhorn_pol_rnk.band_encoder.service import BandEncoderService
from feedhorn_pol_rnk.dish_catalog.contracts import FeedCandidate, ObservationTask
from feedhorn_pol_rnk.dish_catalog.service import DishCatalogService
from feedhorn_pol_rnk.gain_parity.service import generate_synthetic_array_workload
from feedhorn_pol_rnk.pipeline import ArrayRankingPipeline
from feedhorn_pol_rnk.pol_ranker.service import RuleGenerationMismatchError
from feedhorn_pol_rnk.rfi_quarantine.service import RfiQuarantineService


def _with_epoch(tasks: tuple[ObservationTask, ...], epoch: str) -> list[ObservationTask]:
    return [
        ObservationTask(
            t.task_id, t.band_code, t.target_freq_ghz, t.pol_mode,
            t.window_start_mjd, t.window_end_mjd, t.is_mmwave_rare, epoch,
        )
        for t in tasks
    ]


class TestMixedVsSoloParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks, cls.candidates = generate_synthetic_array_workload(candidate_count=40, seed=1417)
        cls.std_tasks = [t for t in cls.tasks if not t.is_mmwave_rare]
        cls.rare_tasks = [t for t in cls.tasks if t.is_mmwave_rare]
        cls.std_ids = {t.task_id for t in cls.std_tasks}
        cls.rare_ids = {t.task_id for t in cls.rare_tasks}
        cls.std_cands = [c for c in cls.candidates if c.task_id in cls.std_ids]

    def test_per_task_scalers_and_quarantine_weights_match_solo_run(self) -> None:
        enc, qsvc, cat = BandEncoderService(), RfiQuarantineService(), DishCatalogService()
        solo_plan = cat.prepare_batch(self.std_tasks, self.std_cands, batch_size=8)
        solo_states = enc.fit_scale_states_by_task({t.task_id: t for t in self.std_tasks}, solo_plan.canonical_order)
        solo_encoded = enc.encode_candidates_by_task(
            {t.task_id: t for t in self.std_tasks}, solo_plan.canonical_order, solo_states
        )
        solo_weights = qsvc.evaluate_batch(solo_encoded).weight_map

        mix_plan = cat.prepare_batch(self.tasks, self.candidates, batch_size=8)
        mix_states = enc.fit_scale_states_by_task({t.task_id: t for t in self.tasks}, mix_plan.canonical_order)
        mix_encoded = enc.encode_candidates_by_task(
            {t.task_id: t for t in self.tasks}, mix_plan.canonical_order, mix_states
        )
        mix_weights = qsvc.evaluate_batch(mix_encoded).weight_map

        # Every standard-band candidate keeps the exact solo-run interference weight.
        for cid, solo_w in solo_weights.items():
            self.assertEqual(solo_w, mix_weights[cid])

    def test_pipeline_standard_leaderboard_identical_in_solo_and_mixed_runs(self) -> None:
        pipe = ArrayRankingPipeline(":memory:")
        solo = pipe.align_and_commit(self.std_tasks, self.std_cands, "solo", "ck-solo", batch_size=8)
        mixed = pipe.align_and_commit(self.tasks, self.candidates, "mixed", "ck-mixed", batch_size=8)
        for tid in self.std_ids:
            solo_board = [r["candidate_id"] for r in solo.rankings_by_task[tid]]
            mixed_board = [r["candidate_id"] for r in mixed.rankings_by_task[tid]]
            self.assertEqual(solo_board, mixed_board)
        # The rare mmWave tasks are still ranked in the mixed response.
        self.assertTrue(self.rare_ids.issubset(set(mixed.rankings_by_task)))
        pipe.close()

    def test_cross_task_shard_corruption_does_not_quarantine_neighbour_task(self) -> None:
        # Two distinct tasks share one physical shard; only one task's shard goes bad.
        t_a = ObservationTask("T-A", "L", 1.42, "LP_HV", 60600.0, 60601.0, False)
        t_b = ObservationTask("T-B", "W", 92.0, "LP_HV", 60600.0, 60601.0, True)
        cands = [
            FeedCandidate("A-1", "T-A", "ANT-1", "FH-L-1", 1.42, 0.35, 30.0, 28.0, 1.2, 0.7, 44.0,
                          "LP_HV", 60600.3, shard_id="shared"),
            FeedCandidate("A-2", "T-A", "ANT-2", "FH-L-2", 1.43, 0.35, 31.0, 29.0, 1.1, 0.7, 44.5,
                          "LP_HV", 60600.4, shard_id="shared"),
            FeedCandidate("B-BAD-1", "T-B", "ANT-3", "FH-W-1", 92.0, 8.5, 24.0, 6400.0, 9.5, 0.6, 46.0,
                          "LP_HV", 60600.3, shard_id="shared"),
            FeedCandidate("B-BAD-2", "T-B", "ANT-4", "FH-W-2", 92.1, 8.5, 23.0, 7800.0, 8.2, 0.6, 46.2,
                          "LP_HV", 60600.4, shard_id="shared"),
        ]
        enc = BandEncoderService()
        tmap = {"T-A": t_a, "T-B": t_b}
        states = enc.fit_scale_states_by_task(tmap, cands)
        encoded = enc.encode_candidates_by_task(tmap, cands, states)
        report = RfiQuarantineService().evaluate_batch(encoded)
        weights = report.weight_map
        # Task A's clean candidates survive even though the shared shard is corrupt for task B.
        self.assertGreater(weights["A-1"], 0.0)
        self.assertGreater(weights["A-2"], 0.0)


class TestResplitAndShuffleReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks, self.candidates = generate_synthetic_array_workload(candidate_count=36, seed=2611)
        self.pipe = ArrayRankingPipeline(":memory:")

    def tearDown(self) -> None:
        self.pipe.close()

    def _board(self, result) -> dict[str, list[str]]:
        return {tid: [r["candidate_id"] for r in rows] for tid, rows in result.rankings_by_task.items()}

    def test_resplit_and_shuffle_return_original_board_without_double_entry(self) -> None:
        first = self.pipe.align_and_commit(self.tasks, self.candidates, "b1", "ck-1",
                                           batch_size=5, mode="micro_batch")
        self.assertFalse(first.idempotent_replay)
        first_board = self._board(first)

        shuffled = list(self.candidates)
        random.Random(7).shuffle(shuffled)
        full = self.pipe.align_and_commit(self.tasks, shuffled, "b1", "ck-1",
                                          batch_size=999, mode="full_batch")
        sharded = self.pipe.align_and_commit(self.tasks, list(reversed(self.candidates)), "b1", "ck-1",
                                             mode="sharded_merge")
        single = self.pipe.align_and_commit(self.tasks, self.candidates, "b1", "ck-1",
                                            batch_size=1, mode="single_record")

        for replay in (full, sharded, single):
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.ledger_version, first.ledger_version)
            self.assertEqual(self._board(replay), first_board)

        overview = self.pipe.ledger_overview()
        self.assertEqual(overview["total_commits"], 1)
        self.assertEqual(overview["active_commits"], 1)
        checkpoints = self.pipe.ledger.list_checkpoints(first.rule_generation)
        # Init checkpoint plus exactly one commit checkpoint.
        self.assertEqual(len(checkpoints), 2)

    def test_same_commit_key_with_different_payload_raises_conflict(self) -> None:
        self.pipe.align_and_commit(self.tasks, self.candidates, "b1", "ck-conflict", batch_size=5)
        with self.assertRaises(LedgerConflictError):
            self.pipe.align_and_commit(
                self.tasks, self.candidates[: len(self.candidates) // 2], "b2", "ck-conflict", batch_size=5
            )


class TestGenerationRoutingAndLateBatches(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks, self.candidates = generate_synthetic_array_workload(candidate_count=36, seed=2611)
        self.v1_tasks = _with_epoch(self.tasks, "RG-2026-v1")
        self.v2_tasks = _with_epoch(self.tasks, "RG-2026-v2")
        self.pipe = ArrayRankingPipeline(":memory:")

    def tearDown(self) -> None:
        self.pipe.close()

    def _board(self, result) -> dict[str, list[str]]:
        return {tid: [r["candidate_id"] for r in rows] for tid, rows in result.rankings_by_task.items()}

    def test_late_old_batch_books_under_own_generation_and_new_batch_under_new(self) -> None:
        old_one = self.pipe.align_and_commit(self.v1_tasks, self.candidates, "old-1", "ck-old-1", batch_size=6)
        self.assertEqual(old_one.rule_generation, "RG-2026-v1")
        self.assertEqual(old_one.ledger_version, 2)

        self.pipe.switch_rule_generation("RG-2026-v2")
        self.assertEqual(self.pipe.ranker.rule_generation, "RG-2026-v2")

        # Late old-generation batch after the switch.
        late = self.pipe.align_and_commit(self.v1_tasks, self.candidates, "late", "ck-late", batch_size=6)
        self.assertEqual(late.rule_generation, "RG-2026-v1")
        self.assertFalse(late.idempotent_replay)
        self.assertEqual(late.ledger_version, 3)

        v1 = self.pipe.ledger.get_rule("RG-2026-v1")
        v2 = self.pipe.ledger.get_rule("RG-2026-v2")
        self.assertEqual(v1.version_num, 3)
        self.assertEqual(v2.version_num, 1)  # new generation never advanced by the late batch
        self.assertEqual(self.pipe.ledger.get_active_rule().rule_gen, "RG-2026-v2")
        # In-memory active ranker stays on the new generation.
        self.assertEqual(self.pipe.ranker.rule_generation, "RG-2026-v2")

        # The late batch is auditable in the ledger under the old generation.
        overview = self.pipe.ledger_overview(limit=20)
        committed = {(c["commit_key"], c["rule_gen"], c["status"]) for c in overview["recent_commits"]}
        self.assertIn(("ck-late", "RG-2026-v1", "COMMITTED"), committed)

        # A fresh new-generation batch advances only the new generation.
        new_one = self.pipe.align_and_commit(self.v2_tasks, self.candidates, "new-1", "ck-new-1", batch_size=6)
        self.assertEqual(new_one.rule_generation, "RG-2026-v2")
        self.assertEqual(new_one.ledger_version, 2)
        self.assertEqual(self.pipe.ledger.get_rule("RG-2026-v2").version_num, 2)
        self.assertEqual(self.pipe.ledger.get_rule("RG-2026-v1").version_num, 3)

    def test_late_old_batch_replay_after_switch_returns_original_board(self) -> None:
        original = self.pipe.align_and_commit(self.v1_tasks, self.candidates, "late", "ck-late", batch_size=6)
        original_board = self._board(original)
        self.pipe.switch_rule_generation("RG-2026-v2")

        shuffled = list(self.candidates)
        random.Random(11).shuffle(shuffled)
        replay = self.pipe.align_and_commit(self.v1_tasks, shuffled, "late", "ck-late",
                                            batch_size=1, mode="single_record")
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(replay.rule_generation, "RG-2026-v1")
        self.assertEqual(self._board(replay), original_board)
        self.assertEqual(self.pipe.ledger_overview()["total_commits"], 1)

    def test_unknown_and_mixed_epoch_generations_are_rejected(self) -> None:
        unknown = _with_epoch(self.tasks, "RG-NOT-REGISTERED")
        with self.assertRaises(RuleGenerationMismatchError):
            self.pipe.align_and_commit(unknown, self.candidates, "x", "ck-x")

        mixed = list(self.v1_tasks)
        mixed[0] = ObservationTask(
            mixed[0].task_id, mixed[0].band_code, mixed[0].target_freq_ghz, mixed[0].pol_mode,
            mixed[0].window_start_mjd, mixed[0].window_end_mjd, mixed[0].is_mmwave_rare, "RG-2026-v2",
        )
        with self.assertRaises(RuleGenerationMismatchError):
            self.pipe.align_and_commit(mixed, self.candidates, "y", "ck-y")


if __name__ == "__main__":
    unittest.main()
