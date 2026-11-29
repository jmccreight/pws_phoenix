"""What the message of a MapMPI.apply costs, and what other messages
would cost (dag_research.md section 13.5: the three apply are 3.2 to
3.7 ms of the divided CONUS step, each an Allreduce of 58,489 values).

No model: arrays of the CONUS sizes. Each rank holds a partial product
on the whole segment grid for each of three Maps, nonzero on the
segments its hrus drain to. A STEP delivers the three Maps' sums:

    3 Allreduce      what MapMPI.apply does now, three times
    1 Allreduce      the three partial products in one message
    3 Reduce         to rank 0 alone
    1 Reduce         the same in one message
    to the owners    each rank sends, for each of the three Maps, only
                     the values of the segments another rank routes,
                     to that rank (one Alltoallv)

For "to the owners" a segment's owner is drawn at random (a rank's
segments are scattered over the grid, as the subtrees are), and a
rank's hrus drain to one contiguous 1/n_ranks of the segments plus
--spill of the next rank's (hrus and segments are numbered by region).

    mpirun -n 8 python experiments/dag_channel/map_message_timing.py [--steps 2000]
"""

import argparse
import time

import numba
import numpy as np
from mpi4py import MPI

N_SEGMENT = 58_489
N_MAPS = 3


@numba.njit
def add_at(target, positions, values):
    for kk in range(positions.shape[0]):
        target[positions[kk]] += values[kk]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--spill", type=float, default=0.1)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    rank, n_ranks = comm.rank, comm.size

    # the segments this rank's hrus drain to
    per_rank = N_SEGMENT // n_ranks
    first = rank * per_rank
    last = min(N_SEGMENT, first + int(per_rank * (1.0 + args.spill)))
    if rank == n_ranks - 1:
        last = N_SEGMENT
    touched = np.arange(first, last)
    rng = np.random.default_rng(0)  # the same owners on every rank
    owner = rng.integers(0, n_ranks, N_SEGMENT)

    partial = np.zeros((N_MAPS, N_SEGMENT))
    partial[:, touched] = 1.0 + rank
    total = np.zeros((N_MAPS, N_SEGMENT))

    # to the owners: this rank's touched segments, ordered by owner
    order = np.argsort(owner[touched], kind="stable")
    send_segments = touched[order]
    send_counts = np.bincount(owner[touched], minlength=n_ranks)
    all_counts = np.array(comm.allgather(send_counts))  # [from, to]
    recv_counts = all_counts[:, rank].copy()
    # the segment of each value this rank receives, in the order received
    recv_segments = np.concatenate(
        comm.alltoall(
            [
                send_segments[owner[send_segments] == qq]
                for qq in range(n_ranks)
            ]
        )
    )
    owned = np.zeros((N_MAPS, N_SEGMENT))
    # one value of each Map travels together
    triple = MPI.DOUBLE.Create_contiguous(N_MAPS).Commit()
    send_rows = np.zeros((send_segments.size, N_MAPS))
    recv_rows = np.zeros((int(recv_counts.sum()), N_MAPS))
    send_displs = np.concatenate(([0], np.cumsum(send_counts)[:-1]))
    recv_displs = np.concatenate(([0], np.cumsum(recv_counts)[:-1]))

    def three_allreduce() -> None:
        for mm in range(N_MAPS):
            comm.Allreduce(partial[mm], total[mm])

    def one_allreduce() -> None:
        comm.Allreduce(partial, total)

    def three_reduce() -> None:
        for mm in range(N_MAPS):
            comm.Reduce(partial[mm], total[mm], root=0)

    def one_reduce() -> None:
        comm.Reduce(partial, total, root=0)

    def owners_without_message() -> None:
        np.take(partial.T, send_segments, axis=0, out=send_rows)
        owned[:] = 0.0
        for mm in range(N_MAPS):
            add_at(owned[mm], recv_segments, recv_rows[:, mm])

    def to_the_owners() -> None:
        np.take(partial.T, send_segments, axis=0, out=send_rows)
        comm.Alltoallv(
            [send_rows, send_counts, send_displs, triple],
            [recv_rows, recv_counts, recv_displs, triple],
        )
        owned[:] = 0.0
        for mm in range(N_MAPS):
            add_at(owned[mm], recv_segments, recv_rows[:, mm])

    add_at(owned[0], recv_segments, recv_rows[:, 0])  # compile

    cases = {
        "3 Allreduce": three_allreduce,
        "1 Allreduce": one_allreduce,
        "3 Reduce": three_reduce,
        "1 Reduce": one_reduce,
        "to the owners": to_the_owners,
        "its copies alone": owners_without_message,
    }
    if rank == 0:
        print(
            f"# {n_ranks} ranks, {N_SEGMENT} segments, {N_MAPS} Maps, "
            f"{args.steps} steps; {MPI.Get_library_version().splitlines()[0]}"
        )
        print(
            f"# to the owners: values a rank sends, over the ranks: "
            f"{all_counts.sum(axis=1).min()} to {all_counts.sum(axis=1).max()}"
        )
        print(
            f"{'ms per step':16s} {'rank 0':>8s} {'median':>8s} {'largest':>8s}"
        )
    for repeat in range(2):
        for label, call in cases.items():
            for _ in range(20):
                call()
            comm.Barrier()
            tic = time.perf_counter()
            for _ in range(args.steps):
                call()
            took = 1000.0 * (time.perf_counter() - tic) / args.steps
            by_rank = comm.gather(took)
            if rank == 0:
                print(
                    f"{label:16s} {by_rank[0]:8.3f} "
                    f"{np.median(by_rank):8.3f} {max(by_rank):8.3f}",
                    flush=True,
                )

    # the sums agree: every owner holds the Allreduce's values of its rows
    one_allreduce()
    to_the_owners()
    mine = owner == rank
    same = comm.allreduce(bool(np.array_equal(owned[:, mine], total[:, mine])))
    if rank == 0:
        print(
            f"# owners hold the Allreduce's sums of their rows: {bool(same)}"
        )


if __name__ == "__main__":
    main()
