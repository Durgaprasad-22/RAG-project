class ReciprocalRankFusion:

    def __init__(self, k: int = 60):

        self.k = k

    def fuse(
        self,
        result_lists,
        top_k: int = 20,
    ):

        scores = {}

        results_by_id = {}

        for results in result_lists:

            for rank, result in enumerate(
                results,
                start=1,
            ):

                chunk_id = result.metadata[
                    "chunk_id"
                ]

                rrf_score = (
                    1.0
                    / (self.k + rank)
                )

                scores[chunk_id] = (
                    scores.get(
                        chunk_id,
                        0.0,
                    )
                    + rrf_score
                )

                results_by_id[
                    chunk_id
                ] = result

        ranked_chunk_ids = sorted(
            scores,
            key=scores.get,
            reverse=True,
        )

        fused_results = []

        for chunk_id in ranked_chunk_ids[:top_k]:

            result = results_by_id[
                chunk_id
            ]
            
            result.metadata[
                "fusion_score"
            ] = scores[chunk_id]

            fused_results.append(
                result
            )

        return fused_results