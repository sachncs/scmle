"""Golden tests for scmle.unsupervised.clustering."""

import numpy
import pandas

from scmle.unsupervised import clustering


class Blobs:
    """Three seeded, well separated groups with a text column."""

    @staticmethod
    def frame(rows=60, seed=0):
        rng = numpy.random.default_rng(seed)
        group = numpy.repeat([0, 1, 2], rows // 3)
        centres = numpy.array([[0.0, 0.0], [5.0, 5.0], [0.0, 6.0]])
        points = centres[group] + rng.normal(scale=0.6, size=(rows, 2))
        frame = pandas.DataFrame(
            {
                "x": points[:, 0],
                "y": points[:, 1],
                "name": [f"n{i}" for i in range(rows)],
            }
        )
        return frame, group


class TestClustering:
    """discover, compare and the method helpers."""

    def test_discover(self, golden):
        frame, group = Blobs.frame()
        report = clustering.Clustering.discover(
            frame, counts=(2, 3), rounds=3, seed=1
        )
        probe = pandas.DataFrame({"x": [0.1, 5.2, -0.2], "y": [0.0, 4.9, 6.1]})
        golden.check(
            {
                "report": report.encode(),
                "labels": report.labels,
                "profile": report.profile,
                "predict": report.model.predict(probe),
                "steps": [name for name, ignored in report.model.steps],
                "compare": clustering.Clustering.compare(group, report.labels),
            }
        )

    def test_agglomerative(self, golden):
        frame = Blobs.frame(seed=2)[0]
        report = clustering.Clustering.discover(
            frame, counts=(3,), methods=("agglomerative",), rounds=2, seed=0
        )
        centroids = report.model.named_steps["cluster"]
        golden.check(
            {
                "report": report.encode(),
                "centers": centroids.centers,
                "clusters": centroids.clusters,
                "fitted": centroids.__sklearn_is_fitted__(),
                "unfitted": clustering.Centroids().__sklearn_is_fitted__(),
                "predict": report.model.predict(frame[["x", "y"]].head(6)),
            }
        )

    def test_helpers(self, golden):
        frame, group = Blobs.frame()
        matrix = frame[["x", "y"]].to_numpy()
        golden.check(
            {
                "build": [
                    type(clustering.Method.create(m, 2, 0).build(0)).__name__
                    for m in clustering.METHODS
                ],
                "build_bad": golden.attempt(
                    clustering.Method.create, "nope", 2, 0
                ),
                "assign": clustering.Method.create("kmeans", 3, 0).assign(
                    matrix, 0
                ),
                "assign_bad": golden.attempt(
                    clustering.Method.create, "nope", 2, 0
                ),
                "stability": clustering.Method.create(
                    "gaussian_mixture", 3, 0
                ).stability(
                    matrix,
                    clustering.Method.create("gaussian_mixture", 3, 0).assign(
                        matrix, 0
                    ),
                    2,
                ),
                "attempt": clustering.Method.create("kmeans", 2, 0).attempt(
                    matrix, 2
                )[0],
                "attempt_single": clustering.Method.create(
                    "kmeans", 2, 0
                ).attempt(numpy.zeros((40, 2)), 2),
                "score": clustering.Candidate.score(matrix, group),
                "score_single": clustering.Candidate.score(
                    matrix, numpy.zeros(60)
                ),
                "fit": clustering.Method.create("kmeans", 3, 0)
                .fit(frame[["x", "y"]], group)
                .predict(frame[["x", "y"]].head(4)),
                "compare": clustering.Clustering.compare(
                    [0, 0, 1, 1], [1, 1, 0, 0]
                ),
            }
        )

    def test_errors(self, golden):
        frame = Blobs.frame()[0]
        holes = frame.copy()
        holes.loc[:40, "x"] = numpy.nan
        golden.check(
            {
                "few": golden.attempt(
                    clustering.Clustering.discover, frame.head(10)
                ),
                "low": golden.attempt(
                    clustering.Clustering.discover, frame, counts=(1, 2)
                ),
                "text": golden.attempt(
                    clustering.Clustering.discover, frame[["name"]]
                ),
                "holes": golden.attempt(clustering.Clustering.discover, holes),
                "many": golden.attempt(
                    clustering.Clustering.discover, frame, counts=(2, 60)
                ),
                "method": golden.attempt(
                    clustering.Clustering.discover,
                    frame,
                    counts=(2,),
                    methods=("nope",),
                ),
            }
        )
