1. kv.rs:323 — alloc_page — allocates a pool page; invalidates stale host dedup slot (hpage_of take + unpin)
2. kv.rs:335 — release — decrements page ref; frees pool page and unpins host dedup when ref reaches 0
3. kv.rs:437 — drop_seq — releases seq pages/slot, checkpoints, parked pages, dsnap bytes
4. kv.rs:616 — truncate — truncates tokens/pages, COW-copies partial page, releases extra pages, drops checkpoints past len, advances QSA frontier and sparse meta
5. kv.rs:692 — fork — shares full pages, copies partial page, allocates new seq, attaches to slot r, restores state + QSA
6. kv.rs:770 — reserve — grows seq page list, calls set_pages when resident
7. kv.rs:950 — rollback — truncates then restores Full/Short state, sealed frontiers, QSA
8. kv.rs:1000 — attach — attaches seq to slot r, set_pages, restores dstate + sparse meta + QSA
9. kv.rs:1030 — detach_slot — detaches slot, saves dstate, drops Short checkpoints
10. kv.rs:1113 — park_detached — moves detached seq pages to host, releases private pages
11. kv.rs:1145 — park — parks resident seq pages/state, releases private pages
12. kv.rs:1183 — unpark — restores parked pages to pool, attaches slot, restores state
13. engine.rs:2661 — set_pages — overwrites resident slot page table
14. engine.rs:2666 — reset_res — zeros conv/rings/tail, clears sealed/sparse/qsa frontier of slot
15. engine.rs:4688 — qsa_advance — overwrites slot QSA frontier
16. engine.rs:4751 — qsa_restore — overwrites slot QSA keys/tail and frontier/disarmed
17. engine.rs:4864 — qsa_disarm — invalidates slot QSA stream
18. engine.rs:4925 — seal_after — seals committed pages, advances sealed frontier
19. engine.rs:4983 — seal_upto_tagged — records/submits seal CB writing sealed frontiers
20. engine.rs:4997 — seal_upto — wrapper to seal_upto_tagged
21. engine.rs:5001 — seal_upto_record — records seal command buffer
22. engine.rs:5538 — preseal_for_bench — writes sealed frontier for slot
23. engine.rs:5631 — spec_after_round — seals accepted prefix, advances QSA frontier
24. engine.rs:6258 — restore_state_snap — overwrites rings/conv/tail/sealed from snapshot
25. engine.rs:6327 — restore_short_snap — overwrites conv/sealed/qsa tail
26. engine.rs:6385 — qsa_tail_restore — overwrites QSA hidden tail
27. engine.rs:6415 — copy_pages_state — copies pool pages to/from host (overwrites page contents)
28. engine.rs:6469 — copy_page — copies one pool page to another (COW)