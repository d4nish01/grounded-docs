# Raft consensus notes

Raft is a consensus algorithm designed to be understandable. It elects a
leader through randomized election timeouts. The leader handles all client
writes and replicates log entries to followers.

A candidate must collect votes from a majority of servers to become leader.
Each server votes for at most one candidate per term. Terms are monotonically
increasing numbers that act as a logical clock.
