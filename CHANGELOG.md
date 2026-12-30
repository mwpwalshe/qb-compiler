# Changelog

All notable changes to [qb-compiler](https://qubitboost.io/compiler), the open-source quantum circuit compiler by [QubitBoost](https://qubitboost.io), will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.14.1 - unreleased

A correctness release. Five rewrite rules produced a circuit that was not the circuit they were
given: four were reported by ArthurShy in #41 and #42, the fifth is the same fault in the default
compile path, found while checking those. A review of the rest of the compile path that followed
found that compiling for a backend left measurements on the wrong qubits. If you compiled a
circuit with measurements for any backend, compiled for `rigetti_ankaa`, or used
`GateDecompositionPass` or `QBGateCancellation` directly, recompile.

```
FIXED
- measured qubits    QBCompiler.compile with a backend moved the gates to the
                     physical qubits it chose and left the measurements on
                     the original ones. on ibm_fez a two qubit circuit ran on
                     143 and 144 and measured 0 and 1. measurements now go
                     through the mapper with the gates around them.
- measurement order  the same path moved every measurement to the end of the
                     circuit, so measure then reset became reset then
                     measure. measurements now stay where they were.
- classical bits     a Qiskit circuit measuring q0 into c1 and q1 into c0 came
                     back measuring into c0 and c1, and a register wider than
                     the measurements was narrowed. the mapping and the width
                     are now kept through compile and through conversion.
- conditions         a gate under a classical condition came out of compile,
                     and out of to_qiskit, with no condition. the condition
                     is now kept, written to Qiskit as an if block and read
                     back from one. a condition on a register wider than one
                     bit, or an if block with an else branch or anything but
                     plain gates inside, is refused with InvalidCircuitError
                     and not guessed at.
- from_qasm          the OpenQASM 2 reader matched one line at a time and
                     skipped what it did not recognise, without a message.
                     the statement after a one line gate definition was
                     dropped, so Qiskit's own exports of ecr, ryy, iswap and
                     others lost gates or came back empty. h q; measure q
                     -> c; and reset q; on a whole register vanished. so did
                     a second statement on a line and a statement split over
                     two. rx(2*(pi/8)) was dropped and rx(pi^2) became
                     rx(0). a program's own gate definition was ignored. it
                     now reads through Qiskit's OpenQASM 2 loader and raises
                     ValueError on anything it cannot read.
- qbc compile        had a second parser of its own with the same faults and
                     two more: cx a[0],b[0] across two registers became
                     cx 0,0, and rx(pi/2) lost its angle. the depth,
                     fidelity and receipt it printed described a different
                     circuit. it now loads the file the way preflight and
                     analyze do, which also means it reads OpenQASM 3.
- to_qasm            wrote ecr, iswap and other gates outside qelib1.inc
                     with no definition, so the output did not load, and
                     could write an empty barrier. a condition was written
                     against the wrong register. gates are now written with
                     their definitions, and a circuit with a conditional
                     gate gets one single bit register per classical bit.
- from_qiskit        raised TypeError on UnitaryGate and PauliGate, and
                     turned mcx, a circuit wrapped with to_gate() and
                     standard gates such as iswap, csx and ccz into opaque
                     placeholders that nothing downstream could simulate or
                     score. standard gates now keep their meaning and
                     anything else is expanded into its definition. reset
                     comes back as a reset. an unbound parameter raises
                     ValueError and says so.
- 1 bit conditions   on Qiskit 2 a condition on a one bit register, the
                     form if(c==1) takes in OpenQASM 2, was refused as if it
                     were a wider register.
- native gates       QBCompiler.compile translated five gates to the
                     backend's own set (h, cx, cz, x, sx) and left the rest
                     as they were. ry, t, swap, iswap, ccx and the like came
                     out untouched, and for IonQ and Quantinuum nothing was
                     translated at all, so the compiled circuit was the
                     right operation in gates the device does not have.
                     every standard gate now ends in native gates on every
                     backend: rz, sx, x, cz on IBM; rx, rz, cz on Rigetti;
                     gpi, gpi2, ms on IonQ; prx, cz on IQM; rz, u1q, zz on
                     Quantinuum. each rule is checked against the unitary
                     it replaces. a gate with no translation is left in
                     place with a UserWarning that names it.
- native gates in Qiskit  to_qiskit wrote gpi, gpi2, ms, prx, u1q and zz as
                     opaque gates with no matrix, so a compiled IonQ or IQM
                     circuit could not be simulated or scored. they now
                     carry their definition.
- bad edges          the mapper read any two qubit error above 2% as exactly
                     2%, so an edge measured at 90% scored like one at 2.5%
                     and could be chosen. the recorded rate is used now. the
                     fidelity_optimal strategy had the same ceiling at 1.9%
                     and the noise model had one at 0.5% for single qubit
                     gates; both are gone. layouts change on any snapshot
                     that holds such an edge.
- zero is a value    a T1, T2 or readout error reported as 0 was read as
                     missing and given the default, in the mapper and in the
                     Qiskit layout plugin. a dead qubit could win. zero is
                     now used as reported, and a value that really is
                     missing ranks behind every measured one.
- layout search      the Qiskit layout plugin stopped after 256 placements
                     in search order and missed the best region of a large
                     device. it now covers the device up to a work budget
                     and logs a warning when the budget cuts it short.
- top ranked layout  CalibrationMapper.transform() could apply a layout
                     other than the best scoring one when some qubits had no
                     two qubit gate, and it discarded a Qiskit seed layout
                     that used the same qubits in a different arrangement.
- three qubit gates  the layout search, ConnectivityCheck and the fidelity
                     estimates looked at the first two qubits of a gate
                     only. ccx(0,1,5) passed the connectivity check on a
                     0-1-2 line, and one Toffoli was rated better than one
                     CX. all operands count now, and a Toffoli is charged as
                     the six two qubit gates it becomes.
- barriers           counted as a layer of depth, as a gate and as a two
                     qubit gate, in the compiler circuit, the IR circuit and
                     the Qiskit analysis passes, and reached the plugin's
                     layout search as an interaction. depth now matches
                     Qiskit's depth(), and idle decoherence is no longer
                     charged to qubits a barrier made look idle.
- too many qubits    compiling a circuit wider than the backend returned a
                     result with no layout. it raises InvalidCircuitError.
- X and Y gates      cost nothing in the routed fidelity estimate, so 501 X
                     gates scored 1.0. they are charged like any single
                     qubit gate.
- calibration age    through a provider, a snapshot with no timestamp or a
                     synthetic one was reported with a measured age. it is
                     reported as unknown, as it already was without the
                     provider.
- provider qubits    a snapshot loaded through a provider was rejected as
                     too small when a qubit appeared only in gate entries.
- H CX H             CircuitSimplifier rewrote H(t) CX(c,t) H(t) as CX(t,c).
                     it is CZ(c,t). it also moved a gate on the control
                     across the two qubit gate, and could cancel an X pair
                     across it.
- controlled rotations CommutationOptimizer deleted a crx, cry or crz pair
                     that summed to 2 pi. the period is 4 pi; at 2 pi the
                     pair is a Z on the control.
- XY4 decoupling     inserted nothing on a target with no native y gate,
                     which is every rz, sx, x device, and the automatic
                     choice did the same whenever it picked XY4. each Y
                     pulse is now written as rz(pi) and x. insert_dd also
                     added a delay instruction to the caller's Target; it
                     works on a copy.
- routers            NoiseAwareRouter and CorrelatedErrorRouter raised
                     IndexError when a route left the circuit's register,
                     chose a path without weighting a SWAP as three gates,
                     and did not report the permutation their SWAPs leave
                     behind. they now widen the register when needed, pick
                     the cheaper path, and return final_layout in the pass
                     metadata.
- error correlation  TemporalCorrelationAnalyzer lined readings up by
                     position, so one missing reading turned a correlated
                     pair into an anti correlated one, and it read the two
                     directions of one gate as a time series.
- budget_aware       ignored the per task fee and accepted jobs over
                     budget: 0.40 dollars of work on a 0.10 dollar budget.
                     the fee is counted, and a budget below the fee alone
                     raises BudgetExceededError.
- QBGateDecomposition opened each gate one level and stopped, leaving gates
                     outside the basis. it now translates all the way and
                     warns about a gate it cannot translate.
- QBCalibrationPass  scoring a Target ignored T1 and T2 and took the best N
                     qubits whether or not they were coupled.
- QBPassManager      an empty coupling map raised TypeError.
- qb_depth_by_type   was a gate count per name, not a depth.
- verify records     the 0.9 notes said ideal simulator runs were tagged and
                     left out of accuracy_summary. the tag was never
                     written, so every simulator run counted as hardware
                     accuracy. verify_viability now writes it. records
                     written before 0.14.1 carry no tag and are still
                     counted; nothing in them says how they were run.
- qb_transpile       the calibration never reached the placement. the layout
                     was set in a stage that Qiskit's own layout stage then
                     cleared, so the circuit went wherever Qiskit's default
                     put it. on a device with two good qubits and three bad
                     ones it chose the bad ones at every optimisation level.
                     the layout stage is now replaced with one built around
                     the calibration layout. when the circuit can be placed
                     on coupled qubits, the calibration picks where, and
                     Qiskit's post-routing re-layout is skipped. when it
                     cannot, as with a QFT where every qubit meets every
                     other, Qiskit's own layout stage runs unchanged; the
                     best qubits one by one are scattered over the device
                     and cost more in SWAPs than they save. the hardware
                     table in the README was produced with the mapper and
                     transpile(initial_layout=...), not with qb_transpile,
                     and does not rest on this.
- passmanager()      passmanager(backend), passmanager(target) and
                     QBPassManager appended their layout pass after Qiskit
                     had already applied a layout. the circuit's layout
                     attribute then described a different circuit, or
                     transpiling raised KeyError. the stage is replaced
                     there too. 600 random circuits through these gave 18
                     wrong distributions and 181 crashes before, none after.
- layout plugin      qb_calibration raised TranspilerError when the
                     calibration covered fewer qubits than the circuit or
                     carried no qubit data, and when its fallback picked a
                     qubit with no couplers. it now falls back to a trivial
                     layout in the first case and stays inside one connected
                     piece of the device in the second.
- empty coupling map a calibration provider with no two qubit data replaced
                     the backend's own coupling map with an empty one, and
                     qb_transpile failed or panicked. an empty map no longer
                     replaces anything.
- global gates       passmanager(target) raised TypeError on a target with a
                     gate defined on every qubit.
- schedulers         the ASAP, ALAP and noise aware schedulers ordered
                     operations by qubit only. a gate under a condition could
                     move ahead of the measurement it reads, and two
                     measurements into one classical bit could swap. the
                     circuit DAG now orders reads and writes of a classical
                     bit as well.
- decomposition      GateDecompositionPass emitted the gates for a conditional
                     gate with no condition. every emitted gate now carries
                     it.
- cirq               to_cirq dropped a condition; it now refuses one. a round
                     trip through to_cirq and from_cirq could swap classical
                     bits; from_cirq now reads the bit back from the keys
                     to_cirq writes. a measurement with an invert_mask or a
                     confusion_map was read as a plain measurement and is now
                     refused.
- pennylane          from_pennylane read every measurement as a Z readout,
                     so expval(PauliX(0)) and state() came through as a Z
                     measurement, and a sample() naming no wires was dropped.
                     anything but a computational basis readout is now
                     refused, and a wireless sample, counts or probs reads
                     every wire. a measurement process in a plain list no
                     longer raises AttributeError, and a QNode that takes no
                     arguments is accepted as the docs said. to_pennylane
                     refuses a condition and a mid-circuit measurement, and
                     orders its samples by classical bit.
- DAG node removal   QBDag.remove_node lost the ordering on one qubit when
                     the neighbours shared two.
- global phase       a Qiskit circuit holding a global phase gate, or a
                     barrier naming no qubits, raised ValueError in depth.
- barrier placement  a barrier reached the layout search as a two qubit gate
                     and could take the best edge from the real gate.
- rigetti compile    QBCompiler on an rx, rz, cz basis rewrote H as
                     rz(pi) rx(pi/2), which is not H. CX goes to CZ through
                     that same H, so it was wrong too. H is now
                     rz(pi/2) rx(pi/2) rz(pi/2). this is the default path for
                     rigetti_ankaa. the IBM path used the right rule and is
                     unchanged.
- H on sx, rz        GateDecompositionPass emitted rz(pi) sx rz(pi), which is
                     SX-dagger. now rz(pi/2) sx rz(pi/2). (#41)
- CX on ecr          GateDecompositionPass emitted rz, ecr, sx, which is not
                     CX. now x on the control, sx on the target, ecr,
                     rz(pi/2) on the control, with x written as two sx when
                     the basis has no x. a basis with ecr but without sx and
                     rz is refused, not guessed at. (#41)
- H-H-H crash        QBGateCancellation raised DAGCircuitError on an odd run
                     of a self-inverse gate. an odd run now leaves one gate.
                     (#42)
- CX across a gate   QBGateCancellation cancelled CX(0,1) H(1) CX(0,1) down
                     to H(1). a pair is now removed only when the second gate
                     directly follows the first on every qubit it touches.
                     (#42)
- passmanager()      QBCalibrationPass, which qb_compiler.passmanager() adds
                     for a backend or target, carried its own copy of that
                     cancellation logic with both faults. it now calls the
                     fixed pass. the fault in how passmanager() set the
                     layout is fixed in the passmanager() entry above.
- three-qubit routing  NoiseAwareRouter and CorrelatedErrorRouter passed a
                     gate on three or more qubits through with its qubits
                     renamed and not brought together, so a ccx could land
                     on qubits with no coupling. such a gate is now opened
                     into cx and one-qubit gates first, and those are
                     routed. a gate with no known decomposition raises
                     ValueError.
- three-qubit layout TopologyMapper and the ML layout predictor read only
                     the first two operands of a gate on three qubits. they
                     now count every pair, as the calibration mapper does.
- uncoupled pairs    score_layout priced a gate between two qubits that are
                     not coupled at the 2% default, the same as a good
                     edge. it is now priced as the swaps that bring them
                     together plus the gate, and as certain failure when no
                     path joins them.
- swap cost          the fidelity estimate charged a swap as one two-qubit
                     gate. swap is charged as three, and iswap, cp, crz, rzz
                     and the like as two.
- fingerprint        calibration_fingerprint changed on every call for a
                     provider over a snapshot with no timestamp, because
                     the provider stands in the time of the call. it now
                     uses the snapshot's own value and is stable.
- silent layout failure  when the calibration layout failed, compile wrote
                     a log line and returned an unplaced circuit. it now
                     also raises a UserWarning, and raises
                     InvalidCircuitError when the calibration it was given
                     covers fewer qubits than the circuit.

CHANGED
- ionq, iqm, quantinuum through Qiskit  passmanager(name), qb_transpile and
                     QBPassManager raised Qiskit's own ValueError about
                     non standard gates for these backends. they now raise
                     QiskitBasisNotSupportedError, which says what to do
                     instead and is still a ValueError.
- compiled depth     compiled_depth and gate counts are higher than in
                     0.14.0 for any circuit that used gates outside the
                     backend's set, because those gates are now written out
                     in native gates. depth_reduction_pct falls with it. the
                     old figures counted gates the device cannot run.
- native conventions gpi and gpi2 take their phase in turns and ms takes
                     (phase 0, phase 1, angle) in turns, as IonQ's API does.
                     prx and u1q take (theta, phi) in radians. zz is the
                     fixed exp(-i pi/4 ZZ). IonQ and IQM have no Z rotation:
                     it is folded into the phase of the gates after it, and
                     what is left on an unmeasured qubit at the end is
                     written as two pi pulses.
- fidelity numbers   estimated_fidelity is lower than in 0.14.0 for circuits
                     with gates on three or more qubits, and for routed
                     circuits with X or Y gates. depth and gate counts are
                     lower for circuits with barriers.
- layout search time the wider search can take seconds on a large device
                     with a long chain: 1.4 s for 20 qubits on a 115 qubit
                     heavy hex here. small circuits are unaffected.
- SECURITY.md        named 0.1.x as the supported version and pointed
                     advisories at a repository that is not this one. both
                     corrected.
- from_qasm errors   an unknown gate or an angle that does not parse used to
                     be skipped or read as zero. both now raise ValueError.
- missing include    a program that uses standard gates without include
                     "qelib1.inc"; is not valid OpenQASM 2. it is still
                     read, with a DeprecationWarning, and will be refused in
                     a later release.
- to_qasm output     gates outside qelib1.inc come with a gate or opaque
                     line above the registers, and a circuit with a
                     conditional gate declares creg c0[1]; creg c1[1]; ...
                     in place of one creg c[n];
- GateOp             two optional fields, clbit and condition, both None by
                     default. existing three argument construction and
                     measure_all() behave as before.
- swap, ccx on ecr   GateDecompositionPass refused SWAP and Toffoli on an
                     ecr basis. they now go through the corrected CX rule.
- cancellation docs  the QBGateCancellation docstring said it merged rotation
                     gates. it never did and now says so.
ADDED
- native_basis       qb_compiler.passes.transformation.native_basis holds
                     translate_to_native and native_definition.
- final_layout       both routers report where each circuit qubit ends up.
- QiskitBasisNotSupportedError  in qb_compiler.qiskit_plugin.
- qubit_order        from_cirq(circuit, qubit_order=...) and
                     from_pennylane(tape, wire_order=...) fix the qubit
                     numbering. without it both readers keep only the
                     qubits something acts on and number them from zero, so
                     a gate on qubits 1 and 3 of four comes back on 0 and 1
                     of two. that default is unchanged and is now written
                     down.
- n_excluded_ideal_sim  accuracy_summary reports it whether or not any
                     record was counted; before, only when none was.
- calibration_layout_stage  builds a complete Qiskit layout stage around a
                     pass that sets a layout: the pass, then ancilla
                     allocation and layout application if it placed the
                     circuit, or a fallback stage if it did not.
                     qb_transpile, QBPassManager, passmanager() and the
                     registered plugin all use it.
- equivalence tests  every rewrite rule in these three passes is compared to
                     the gate it replaces as an operator, up to global phase,
                     plus 40 random circuits through the cancellation pass.
                     the earlier tests checked gate names and counts, which
                     is how a wrong angle passed. 36 of the new tests fail on
                     0.14.0.
```

## 0.14.0 - 2026-11-08

0.13.3 below was prepared and not published on its own. Everything in it ships in 0.14.0.

```
ADDED
- tendrils           every vendor, format and toolkit qb-compiler reaches is
                     declared in one shape: what it supports, its dated price
                     rows, its calibration source and its label. built in:
                     ibm, ionq, iqm, quantinuum, rigetti, openqasm2,
                     openqasm3, qiskit, cirq, pennylane. other packages add
                     their own through the qb_compiler.tendrils entry point
                     group, without changing this package.
- qbc tendrils       lists them, with whether a dated validation record covers
                     today. a record covers 90 days. the labels are the ones
                     qbc when prints.
- qbc tendril check  the conformance check on one tendril, or on a JSON
                     declaration with --file. every check is named and says
                     what it found. --sign signs the receipt with the
                     submitter's key. exit 0 conforms, 2 does not, 3 could
                     not run. built-in formats also send a GHZ-3 circuit
                     through and back.
- ibm record         the ibm validated label now names the job it rests on,
                     d6qknvfr88ds73dch6r0 on ibm_fez, committed 2026-03-14,
                     and a test checks its sha256. the listing shows that
                     record expired on 2026-06-12.
- TENDRILS.json      the list, with a test that keeps the built-in rows in
                     step with the code.
```

## 0.13.3 - prepared 2026-10-04, shipped in 0.14.0

```
FIXED
- record attribution the IBM Fez records the loader reads and the checks were
                     measured on are Samuel Stein's public release, Zenodo
                     doi:10.5281/zenodo.20768087, CC BY 4.0. they are not
                     ours. the loader said they were not a public dataset;
                     it now names the release, and the docs, the CLI help
                     and the record metadata cite it. the reversed rounds
                     are Qiskit's bit order, highest bit first, not a fault
                     in the release. no number and no check changes.
ADDED
- qbc hello          prints how to tell us you are running it on real data:
                     the Discussions page and an address. sends nothing.
CHANGED
- README             the front page now leads with what 0.13 added, the
                     record checks and the dated prices, with the install
                     line that carries the record extra.
- dependabot         one grouped pull request a month instead of a queue.
```

## 0.13.2 - 2026-09-18

0.13.0 was tagged and never published. 0.13.1 was published and withdrawn the same day. 0.13.2 is
the first release of everything below.

```
FIXED
- price table        re-checked against the vendor pages on 2026-09-17 and
                     wrong, not merely stale. iqm_garnet 0.00045 -> 0.00145
                     and iqm_emerald 0.00020 -> 0.00160, both understated
                     against the Amazon Braket page by 3.2x and 8x.
                     rigetti_ankaa 0.00035 -> 0.0009, the old figure was the
                     Aspen generation price, corrected from the AWS price
                     list 2026-09-18. rigetti_cepheus added at 0.000425.
                     ionq_aria and rigetti_ankaa are no longer on the Braket
                     pricing page; the rows stay so an existing config still
                     resolves, the notes name the source of each number, and
                     the AWS price list still carries aria at 0.03.
                     PRICING_AS_OF 2026-09-17, the date of the full page
                     review; the two rows re-read on the 18th carry that
                     date in their notes.
- ionq cost estimate config.py carried 0.30 per shot for aria and forte,
                     which is Braket's flat per-task fee copied in as if it
                     were a per-shot price. aria estimates came out ten
                     times high, forte nearly four. config.py now reads
                     cost_per_shot from cost/pricing.py, which is the single
                     source, and a test fails if the two ever diverge again.
- price provenance   three of the five vendors do not sell shots. the IBM
                     rows are a throughput conversion from 1.60 per second
                     and now say so with the assumed rate; the quantinuum
                     row is a model and now carries the HQC formula, the
                     12.50 per HQC the Standard plan implies, and the
                     circuit that 8.00 per shot corresponds to. AQT Ibex-Q1
                     and QuEra Aquila are named as on Braket and absent
                     here, with no spec to hang them on.

ADDED (all free)
- dynamic pricing     prices now say where they came from. live, cached or
                      static, with the date each one was last checked against
                      the vendor. nothing fetches at import and nothing
                      fetches at all unless asked: --live, prefer_live=True or
                      QBC_PRICING_LIVE=1, one attempt, 5 second timeout, then
                      the shipped table with the reason recorded.
- billing models      per shot for braket, per second for IBM, per gate shot
                      for IonQ on azure, per HQC for quantinuum. three of the
                      four vendors do not sell shots, so job_cost returns a
                      breakdown carrying the number AND the assumptions it
                      stood on, never a bare float. a model that needs gate
                      counts and is not given them falls back to a per-shot
                      approximation and says so in the breakdown.
- signed price feed   schema qb.pricing_feed.v1, ed25519 over the canonical
                      JSON of everything but the signature. the public key
                      ships in the package, so a feed verifies offline. a feed
                      whose signature does not check out is REFUSED, never
                      used with a warning, and the refusal is in the status
                      reason. verified feeds cache at
                      ~/.qb-compiler/pricing_cache.json with a 24 hour TTL.
- qbc pricing         show / verify. show lists every backend with its billing
                      model and where its number came from; verify checks a
                      feed's schema and signature offline, exit 0 verified,
                      2 refused.
- pricing in receipts qbc when and qbc measure-plan take --live and carry
                      pricing_status, pricing_as_of, pricing_source and
                      pricing_signature_verified in --json, with the billing
                      assumptions per row. qbc when gains a Pricing column
                      beside Data; qbc measure-plan gains --backend and prices
                      the grouped shot count on it. qbc doctor --live reports
                      whether the feed is reachable and verified.
- docs                docs/pricing.md: what live, cached and static mean, the
                      billing models and their assumptions, the feed schema,
                      and what a refusal looks like.
- qb_compiler.record  eight checks on how a QEC record was built, run before
                      a decoder result on it means anything. round profile,
                      endpoint agreement, event density, type consistency,
                      time mirror control, state profile, model fingerprint,
                      label reconstruction. every one is listed as run, or
                      skipped naming the field it wanted.
                      shipped thresholds, overridable per check, each with
                      its measured reason in the source. round profile and
                      event density decide the verdict, and the model
                      fingerprint too when you supply one to check against;
                      the rest report without voting. endpoint agreement and
                      time mirror control are one sided by design, calling a
                      fault only on its signature and passing a record that
                      gives them nothing to read, because a check with no
                      power on a record should not vote against it. round
                      profile judges only a record that declares a quiet
                      first layer in meta["first_layer_premise"], which the
                      ibm_fez and quera loaders set for their platforms. on
                      a platform where preparation and final readout are
                      the noisy part, a correctly built record is loud at
                      both ends and flat between, so a record that declares
                      nothing has its layer profile reported and the check
                      abstains: SKIP, out of the critical set, never a fault.
- record loaders      ibm_fez_repetition handles the round order these runs
                      store backwards. reading them as stored gives 3.83
                      percent logical error at d5 r5 against 1.62, and 9.69
                      at d11 r11 against 1.43, with nothing raising.
                      quera_surface builds detectors through the framework
                      published with that dataset and refuses the naive
                      construction, which gives an event rate of 0.45
                      against 0.13. no dataset redistributed, no third party
                      code vendored.
- record .npz         one file, named keys, declared dtypes. a wrong dtype
                      or a wrong shape is a refusal, not a coercion: a
                      record quietly widened from uint8 still decodes, and
                      the number it gives is wrong where nothing can see it.
- record residual     held-out bits per shot that a feature block adds over
                      a decoder's own output, against a floor built from
                      geometry and shot permutation nulls. reports the
                      number, the floor, both AUCs, the fold kind and the
                      seed. a comparison against one decoder's summary on
                      one record, not a decoder benchmark; the report reads
                      nothing into either number.
- qbc record          validate / residual / load-fez. summary to stderr,
                      JSON to stdout. exit 2 when a critical check fails,
                      3 when it could not run.
- record extra        pip install 'qb-compiler[record]' for stim, pymatching
                      and scikit-learn. the checks that neither decode nor
                      fit need numpy only.
- docs                docs/record.md: both construction traps with the
                      numbers each one leaves behind, the check table, where
                      the shipped thresholds came from, and what the
                      residual does and does not say.
```


## 0.12.0 - 2026-08-20

Full notes: `docs/release/RELEASE_NOTES_0.12.0.md`.

```
FIXED
- selection_receipt   now records the executed layout. previously recorded the
                      recommendation regardless of what ran. pass
                      executed_layout=, get the layout that ran, the
                      recommendation, and score_penalty_vs_recommended.
                      schema stays qb.selection_receipt.v1, additions additive;
                      score_breakdown comes back empty with a note when
                      executed differs from recommended, because the breakdown
                      belongs to the recommendation.
- signing             one persistent ed25519 key at ~/.qb-compiler/signing_key
                      (0600, or QBC_SIGNING_KEY), fingerprint in the receipt.
                      previously sign=True minted a keypair per call and
                      embedded its public half in the receipt it signed, which
                      attests to nothing; treat no 0.9.0 to 0.11.0 signature as
                      evidence of origin, re-issue anything load bearing.
                      sign=True raises when it cannot sign.
- calibration age     calibration_freshness reads ISO strings, datetimes and
                      epochs. previously datetimes only, so most snapshots
                      reported no age. timestamp_status: measured / absent /
                      unreadable / synthetic / clock-skewed.
- qec_preflight       matching_faithfulness field, always "not_assessed".
                      nothing here checks whether matching is faithful on the
                      model it was handed. the gap is named, not closed.
- badges              coverage names the enforced floor and links to it,
                      previously a hardcoded 60 percent behind an empty link.
                      docs badge points at the docs site. unsigned receipt
                      string says "unsigned", the SDK pitch is gone.

ADDED (all free)
- qbc verify-receipt  offline signature check for any receipt this package
                      emits. VERIFIED / UNSIGNED / NO_KEY / INVALID_SIGNATURE /
                      LEGACY_SELF_SIGNED / MALFORMED, only VERIFIED passes.
                      pure python ed25519 fallback, works on a base install.
- qbc chem-audit      five integrity checks on a qubit hamiltonian file.
                      ACCEPT / INCOMPLETE / REFUSE, --strict, --json. reads
                      grouped JSON, flat terms, OpenFermion, SparsePauliOp.
- qbc measure-plan    measurable terms, QWC settings, grouping factor, largest
                      group, shots at your rate. structural counts only.
                      corpus it was built against: setting count spans 1.79x
                      at 12 qubits, 1.59x at 16; qubit count does not predict
                      where a molecule lands.
- qbc corpus          list / show / verify. pinned sha256, publisher URL, DOI
                      and citation for public QEC datasets, hard refusal when
                      your copy does not match. nothing redistributed.
- rank_layouts        CalibrationMapper.rank_layouts() and score_layout(),
                      public API. max_overlap drops the near-duplicate that is
                      the same hardware with the labels permuted.
- calibration_freshness on every selection receipt, with tolerance_basis
                      stating the 30 minute tolerance is a builtin default,
                      not a measurement of your device.
- qbc doctor          names the qiskit 1.x + qiskit-ibm-runtime >= 0.40
                      pairing that raises TranspilerError on a plain
                      transpile, prints the workaround.
- github action       action.yml runs the free checks in CI.
                      docs/github-action.md.
- citation            CITATION.cff, paper.md, paper.bib. DOI not minted yet.
- docs                receipts, chemistry, corpora, github-action pages, new
                      commands in the CLI reference.
```


## 0.11.0 - 2026-07-27

Minor rather than patch: two CLI options and a new public field on `BackendValue`.

```
CHANGED
- qbc when            neutral cross-vendor advisor. ranks backends by
                      predicted fidelity per dollar across every configured
                      vendor rather than one, which is the comparison a
                      vendor SDK cannot give you. two new options:
                      --backend/-b, repeatable, names the set to rank, and
                      --json for a machine-readable advice receipt
                      (qb.cross_vendor_advice.v1), unsigned and
                      community-tier like the other --json receipts.
- BackendValue        new validation field, shown as a Data column, so every
                      ranked row states the provenance of its own numbers:
                      validated where the fidelity model is validated against
                      that backend's real hardware, UNVALIDATED where an
                      adapter exists but has not been proven on the device,
                      fixture-only, or no-adapter. unvalidated rows also
                      carry a note saying so in words. only IBM is validated
                      today, so a cross-vendor table is mostly UNVALIDATED,
                      and it says so rather than letting a model estimate sit
                      next to a measurement as though they were the same kind
                      of thing. the labels derive from the calibration
                      registry's live status, so they cannot drift from what
                      qbc backends reports. tests pin both the derivation and
                      the fact that no vendor is currently labelled validated
                      except IBM.
```

## 0.10.0 - 2026-07-27

First release published to PyPI since 0.7.0, so installing it brings everything in 0.8.0
(ObservableGate, the QEC decoder-input correctness audit, and its `qbc dem-audit` /
`qbc dem-canonicalize` commands) and 0.9.0 (selection receipts for calibration-aware layout) as
well as the changes below. See those entries further down for detail.

Minor rather than patch: this adds public API and changes one returned value. `BudgetOptimizer`
now recommends `budget_optimal` / `depth_optimal` where it previously returned `speed_optimal` /
`cost_optimal`. Anything reading that string sees different values; anything passing it to
`QBCompiler`, which is what it is for, now works where it previously raised.

```
FIXED
- entry points        check_viability() and QBCompiler.compile() accept the
                      same circuit. previously check_viability took a Qiskit
                      QuantumCircuit and compile took a
                      qb_compiler.QBCircuit, so running both on one object,
                      which is what the tutorials describe, raised either an
                      AttributeError thrown from inside Qiskit's transpiler
                      or an InvalidCircuitError naming a type the caller
                      never chose. both now accept a Qiskit circuit, the
                      public QBCircuit, or the IR circuit, via the new
                      any_to_qiskit and any_to_compiler_circuit converters.
                      unconvertible input still raises, with a message naming
                      what is accepted.
- BudgetOptimizer     its recommendations can be passed to the compiler.
                      previously it returned strategy names from the
                      qb_compiler.strategies registry (speed_optimal,
                      cost_optimal) that QBCompiler does not accept, so the
                      documented "find the cheapest backend, then compile
                      with the recommended strategy" flow raised ValueError
                      for any backend under $0.10 per shot, which is every
                      IBM device. recommendations now use the compiler's own
                      vocabulary, mapping the three cost tiers onto its three
                      optimization levels.
- ML layout predictor used only on the hardware it was trained on. only
                      ibm_heron weights ship, but the predictor was loaded
                      for every backend. because it narrows the candidate
                      qubit set before scoring, patterns learned on a fixed
                      coupling superconducting device were filtering layouts
                      on all to all trapped ion hardware. everything else now
                      uses the full calibration-driven search.
- layout selection    _get_two_qubit_error rescanned the whole gate map on
                      every call, tens of thousands of times per compile. it
                      is now indexed once by qubit pair, which cut layout
                      selection from roughly 61s to 3s for a small circuit on
                      an all to all backend. results are unchanged: the
                      indexed lookup was checked against the previous one
                      across every qubit pair on four backends.
- qbc backends        works on installs without the optional vendor SDKs. the
                      availability probes for Quantinuum and Azure passed a
                      dotted module path to importlib.util.find_spec, which
                      imports the parent package in order to locate a
                      submodule and therefore raises ModuleNotFoundError when
                      that parent is absent, rather than returning None.
                      every vendor SDK is an optional extra, so a default
                      pip install qb-compiler has none of them, and qbc
                      backends exited 1 with a traceback instead of listing
                      the backends. the probes now report an absent SDK as
                      unavailable, so the backend is still listed with
                      deps: no. covered by a test that simulates each vendor
                      SDK being missing, so the result no longer depends on
                      what the test machine has installed.

CHANGED
- package root        exports 64 names instead of 50. since 0.7.0 the
                      headline additions (ObservableGate, selection receipts,
                      the multi-vendor calibration registry) were reachable
                      only by full module path, so dir(qb_compiler) showed
                      none of them. added: audit_dem, audit_matrices,
                      canonicalize_dem, preflight_dem_gate,
                      ObservableAuditResult, CalibrationMapper,
                      CalibrationMapperConfig, selection_receipt,
                      calibration_fingerprint, get_calibration_provider,
                      all_backend_statuses, get_backend_status,
                      any_to_qiskit and any_to_compiler_circuit.
- import cost         names resolve on first use (PEP 562) rather than at
                      import, so the larger surface costs nothing. import
                      qb_compiler went from about 490ms to about 70ms and no
                      longer pulls numpy or package metadata. a type-checking
                      block re-states every export so editors and mypy still
                      resolve them, and the test suite asserts that the
                      export map and __all__ agree and that every entry
                      resolves.
- FidelityCircuit     qb_compiler.noise.QBCircuit renamed. three unrelated
                      classes shared the name QBCircuit, and this one was
                      exported, so from qb_compiler.noise import QBCircuit
                      returned a fidelity descriptor with none of the public
                      circuit's methods.
```

## 0.9.0 - 2026-07-27

```
ADDED
- selection_receipt   qb_compiler.passes.mapping.selection_receipt. a
                      signed-passport-ready record of the layout
                      CalibrationMapper chose and why: its layout, score, and
                      per-signal breakdown (gate error, coherence, readout,
                      T1 asymmetry, temporal correlation) plus a stable
                      calibration fingerprint. derived purely from the
                      mapper's PassResult, so it never re-implements the
                      layout objective. unsigned by default; sign=True uses
                      the QubitBoost SDK's Ed25519 signer, soft-imported only
                      if present, and degrades to an unsigned receipt with a
                      pointer otherwise. Apache-2.0, zero paid-SDK
                      dependency.
- exports             CalibrationMapper and CalibrationMapperConfig from
                      qb_compiler.passes.mapping. previously importable only
                      by full module path.

FIXED
- native gate test    test_qb_transpile_reduces_to_native_gates asserted cx
                      as the IBM Fez native 2Q gate. Fez is a Heron r2 device
                      whose native 2Q gate is cz. the test now derives the
                      allowed set from IBM_HERON_BASIS, the codebase's own
                      basis definition, so it cannot drift from the
                      transpiler target.
```

## 0.8.0 - 2026-06-27

The correctness-preflight release. qb-compiler gains ObservableGate, a QEC decoder-input
correctness audit. A stim DEM error mechanism carries detectors, logical-observable masks, and a
probability. A decoder-input canonicalization that merges by detector signature alone can collapse
detector-identical but logical-distinct mechanisms and erase the logical frame, which can inflate
the logical error rate. ObservableGate detects that condition before decoding and offers an
observable-preserving canonical form.

```
ADDED
- observable_gate     audit_matrices (pure-numpy invariant, no stim),
                      audit_dem, canonicalize_dem, preflight_dem_gate, and
                      ObservableAuditResult, a PASS/WARN/FAIL receipt with
                      mixed-group count, mixed probability mass and
                      worst-mask ratio.
- qbc dem-audit       model.dem, CI-safe exit codes: 0 PASS, 1 WARN with
                      --strict, 2 FAIL. --json emits a machine-readable
                      community-tier receipt.
- qbc dem-canonicalize
                      model.dem -o safe.dem, the observable-preserving
                      canonical form. merges only exact
                      (detectors, observables) duplicates, keeps
                      detector-identical / logical-distinct mechanisms
                      separate.
- qec_preflight       attaches an observable_audit receipt to its result and
                      prints its status.
- tests               the pure-numpy core runs in base CI without the
                      [ising] extra.

SCOPE (honest)
- standard paths      surface/repetition and the full bivariate-bicycle /
                      Gross family ([[72,12,6]] ... [[144,12,12]] ...
                      [[288,12,18]], X and Z basis) audit PASS. decomposed
                      DEMs are XOR-benign.
- the hazard          real and measured: color_code:memory_xyz d3, ~60%
                      relative LER inflation under naive detector-only
                      merging, on graphlike DEMs with genuine
                      detector-identical / logical-distinct mechanisms.
- licensing           ObservableGate and its receipts are free and open
                      source. signed receipts, batch reports, shared
                      dashboards and CI policy bundles are QubitBoost Pro.
                      see docs/open-core.md.

HARDENED
- ML checkpoint       unsafe-deserialization path in the optional ML-decoder
                      loader fixed with torch.load(weights_only=True), plus a
                      CI guard against future regressions.
- qbc compile         a resource-exhaustion case is now bounded.
- CLI                 clean errors and exit codes for malformed or
                      wrong-type inputs and bad output paths.
- gates               709 tests, unit plus security plus adversarial. ruff
                      and mypy clean.
```

## 0.7.0 - 2026-06-12

Folds the planned 0.5.3, 0.6 and 0.7 roadmap buckets into one release, plus the QEC experiment
preflight pulled forward from 0.8.

The trust-layer release: every number qb-compiler prints now carries its uncertainty, its
provenance, or both, and the package gets a memory.

```
ADDED
- error budget        viability results break fidelity loss down by source,
                      two-qubit gates against readout, with pct-of-loss
                      rendering.
- fidelity band       estimates print with a typical-abs-error band derived
                      from the committed Fez hardware validation pairs (n=6,
                      GHZ family, model runs optimistic; provenance comment
                      in code).
- calibration age     on preflight, with a suggestion when the snapshot is
                      stale.
- verify mode         build_mirror / run_mirror / verify_viability compare
                      the prediction against a mirror-circuit measurement, a
                      success proxy, honestly disclaimed. qbc verify runs it
                      on aer. records grow a local predicted-vs-actual
                      accuracy log; ideal-sim runs are tagged and excluded
                      from accuracy_summary by default.
- compilation receipts
                      a passport per compile: predicted fidelity plus band,
                      error budget, calibration age, versions, seed, layout,
                      in a local jsonl store. regression_check flags a drop
                      only beyond the combined error bands and never blocks
                      anything.
- best-of-n           qb_transpile n_seeds sweeps the transpiler and returns
                      the candidate with the best calibration-aware fidelity
                      score. return_candidates exposes the per-seed evidence;
                      the fallback path returns a tagged single candidate.
- rank_value          fidelity-per-dollar ranking, exposed as qbc when, with
                      a naive calibration trend per backend. explicitly no
                      forecasting.
- shot budgets        shots_for_expectation, shots_for_rate.
- backend discovery   from the user's own runtime service, plus pub-aware
                      preflight.
- qec preflight       memory-experiment preflight on stim + pymatching:
                      projected ler band, detector fraction,
                      shots-for-confidence.
- ising telemetry     IsingDecodeResult, bounded opt-in harness telemetry,
                      provenance hashes. closes the v0.5.0 design doc.
- bundled snapshots   a small calibration snapshot set ships in the wheel, so
                      qbc when and fixture-based preflight work from a pip
                      install. point QBC_CALIBRATION_DIR at your own
                      snapshots for fresh data.
- py.typed            the typing claim in pyproject is now true.

FIXED
- heron basis gates   corrected to cz in BACKEND_CONFIGS (fez, torino,
                      marrakesh). the 0.5.2 entry below says heron r2 uses
                      ecr. that was wrong; heron's native two-qubit gate is
                      cz.
- gate registry       stale marketing claims removed. the old optgate
                      multiplier was retracted in april and should not have
                      still been shipping. safetygate qualifier neutralised.
- ionq prices         aria 0.03, forte 0.08 usd. 0.30 is braket's per-task
                      fee, now modelled separately. the price table gains a
                      last-reviewed stamp and a staleness warning.
- local store         corrupt lines no longer brick reads. they are skipped
                      with a logged count.

CHANGED
- ci                  tests qiskit 1.4 and 2.3.
- ising extra         requires pymatching >= 2.3 (enable_correlations).
```



## [0.5.2] - 2026-04-30

```
CHANGED
- qb_transpile        accepts a Qiskit backend object directly, not only a
                      string name. qb_transpile(circuit, backend=...) used to
                      require a string in BACKEND_CONFIGS; it now also takes
                      a Qiskit BackendV1 / BackendV2 instance, in which case
                      basis_gates and coupling_map are pulled from
                      .configuration() / .target / .basis_gates at runtime.
                      this closes the class of bug where the registry's
                      hardcoded basis_gates drifts from the real device:
                      BACKEND_CONFIGS["ibm_fez"] shipped cx as the native 2q
                      gate, IBM Heron r2 (Fez, Marrakesh) uses ecr, so the
                      routed circuit emitted cx and IBM Runtime rejected it.
                      the same trap waits for any future Heron-family
                      gate-set update. querying the live backend avoids it
                      permanently.
- backward compat     the string path is unchanged. callers passing
                      backend="ibm_fez" keep the legacy registry behaviour.
                      the registry entries for ibm_fez, ibm_marrakesh and
                      ibm_torino were left as-is on purpose; the object path
                      makes them advisory rather than load-bearing for
                      transpilation.
- tests               3 new integration tests: the object path, the legacy
                      string path unchanged, and the error case where a
                      backend object exposes none of the inspected
                      attributes.
```

```python
from qiskit_ibm_runtime import QiskitRuntimeService
service = QiskitRuntimeService()
backend = service.backend("ibm_fez")

# v0.5.1 and earlier (still works, still emits stale cx for Heron):
compiled = qb_transpile(circuit, backend="ibm_fez", ...)

# v0.5.2 (recommended): pulls live ecr basis from the backend itself
compiled = qb_transpile(circuit, backend=backend, ...)
```

## [0.5.1] - 2026-04-27

Connectivity-aware chain selection. Closes the v0.5.0 UCCSD/HEA regression.

v0.5.0 had three latent bugs that combined to make the live-calibration path underperform the v0.4
static-fixture path on dense-1q workloads (UCCSD, hardware-efficient ansatzes). v0.5.1 fixes all
three. Headline benchmark result on IBM Fez (n=30 random seeds, paired Wilcoxon signed-rank,
Bonferroni-adjusted, classical noise-aware fidelity scoring against a fresh live calibration
snapshot):

| Comparison                       | v0.5.0 (broken) | v0.5.1 (fixed)        |
|----------------------------------|-----------------|------------------------|
| v0.5 vs v0.4 fixture path        | 2W / 3L / 3T    | **0W / 0L / 8T**       |
| v0.5 vs Qiskit `optimization_level=3` | 3W / 5L / 0T  | **5W / 2L / 1T**       |
| UCCSD-H4 vs Qiskit (median delta) | -3.9 % (loss)  | **+12.3 %** (p<0.0001) |
| QAOA-8 ring p=2 vs Qiskit         | +13.9 %        | +8.8 % (p<0.0001)      |
| HEA-8 d=4 vs Qiskit               | -5.5 %         | +0.3 %                 |

Full circuit suite + raw data:
`QubitBoost-internal/experiments/qb_compiler_v0_5_benchmarks/`.

### Hardware companion (re-run, n=16 supersedes initial n=4)

The initial release (2026-04-27 17:24 UTC) reported a hardware companion result of "v0.5.1 lands
6.4 mHa closer to E_RHF than Qiskit opt=3" on the H2O 4e4o HF state on IBM Fez at n=4 reps per
arm. **A 90-minute follow-up at n=16 reps reversed the verdict**: same circuit, same layouts, but
Qiskit opt=3 came in at |delta E_RHF| = 7.21 mHa against v0.5.1's 12.33 mHa. The 5.12 mHa gap at
n=16 is below 1 sigma of the combined SEMs (~12.5 mHa), so the honest verdict is **statistically
equivalent on this single circuit at p=0.05**. The initial n=4 win was a tail event; the n>=5,
ideally n=8, hardware-claim rule applies and n=4 was below threshold for any defensible
single-circuit verdict.

The classical n=30-seed benchmark above is unaffected: different sample-size regime, paired
comparison rather than absolute, drift-isolated by scoring against a single fresh snapshot for
both arms. **The +12.3% UCCSD-H4 estimated-fidelity result vs Qiskit stands.**

A larger statistical-power hardware run (n>=32, multi-window) is scheduled for v0.5.2 to make a
hardware-validated absolute claim defensible.

```
FIXED
- chain selection     the load-bearing fix. QBCalibrationLayout previously
                      picked the N best-scoring physical qubits regardless of
                      whether they formed a connected subgraph on the device
                      coupling map. on dense-2q circuits that picked qubits
                      scattered across the chip, forcing the downstream
                      router to insert many SWAPs and crashing post-routing
                      fidelity. v0.5.1 adds _vf2_calibration_aware(), which
                      uses rustworkx.vf2_mapping to enumerate subgraph
                      isomorphisms of the circuit's 2q interaction graph onto
                      the device coupling map and scores each candidate by
                      sum(per-qubit scores) + sum(per-edge gate errors x
                      interaction count). falls back to the v0.5.0
                      topology-blind path if VF2 finds no mapping, for
                      instance when the circuit has no 2q interactions.
- gate-error pooling  v0.5.0's _build_qubit_scores pooled single-qubit and
                      two-qubit gate errors into a single arithmetic mean.
                      with the v0.5 live calibration's full coverage the
                      small 1q errors (~1e-4) diluted the larger 2q errors
                      (~5e-3) by ~5x, distorting score ordering. v0.5.1
                      tracks gate_error_1q and gate_error_2q on separate
                      score keys with weights w_2q=0.40, w_1q=0.00. the 1q
                      signal is captured but weighted at zero, because the
                      connectivity-aware scorer above does not usefully
                      consume it without per-edge 1q modelling; that is
                      scheduled for v0.6.
- _provider_to_dict   LiveCalibrationProvider unwrapping. called with a
                      LiveCalibrationProvider, the materializer's
                      getattr(provider, "_props") returned None, because the
                      BackendProperties lives at provider._snapshot._props,
                      one level deeper. the materialised calibration dict was
                      missing coupling_map, n_qubits and basis_gates, and
                      without coupling_map the new VF2 path was a silent
                      no-op. fixed by drilling into _snapshot._props when
                      _props is absent at the top level.

DEPRECATED
- nothing             v0.5.1 is wire-compatible with v0.5.0.
```

### Notes on prior v0.5.0 release notes

The v0.5.0 entry below carries a workload-dependent regression disclosure that is now obsolete.
The regression is closed in v0.5.1. Treat v0.5.1 as the authoritative version; v0.5.0 is retained
below for historical context.

## [0.5.0] - 2026-04-26

Live calibration end-to-end against real backends. The `LiveCalibrationProvider` path stops being
a stub: it delegates to a working `qubitboost_sdk.calibration.CalibrationHub`.

### Architectural scope of v0.5: the "in-process tier"

```
SHIPS
- CalibrationHub      a Python class that runs inside whatever process
                      imports qubitboost_sdk.calibration: qb-compiler, a
                      notebook, a script. on-demand fetch from IBM Quantum
                      via qiskit-ibm-runtime. per-user disk JSON cache at
                      ~/.cache/qubitboost/calibration/ with 30-min TTL. each
                      consuming process holds its own hub instance and its
                      own view of the disk cache.

DOES NOT SHIP
- background daemon   no polling daemon.
- shared cache        no Redis or other shared cache, no cross-process
                      synchronisation.
- HTTP surface        no FastAPI endpoint, no Hardware Observatory page
                      consumer.
- rate-limit budget   not shared across consumers. today two parallel
                      processes can both fetch the same backend within
                      seconds of each other. for the demo that is fine.
```

The PM2-managed daemon, Redis cache, FastAPI endpoint and Observatory page are scoped at
QubitBoost-internal `sales/CALIBRATION_HUB_DESIGN.md` and are scheduled for a follow-on release.
They are not implied or required by v0.5.

### Authentication

`LiveCalibrationProvider` (and `CalibrationHub`) authenticate to IBM via a saved-credential
profile resolved by `QiskitRuntimeService(name=...)`. The default profile name is
`"qubitboost_cloud"`. External users must save their own IBM credentials before invoking the live
provider::

    from qiskit_ibm_runtime import QiskitRuntimeService
    QiskitRuntimeService.save_account(
        name="my_account", channel="ibm_quantum", token="...",
    )

then pass `account="my_account"` to either constructor. No tokens are embedded in the package. No
environment variable is read in v0.5. Profile resolution is identical to plain
`QiskitRuntimeService` use.

### Freshness contract (locked)

```
- cache age 0-30 min  default cache_ttl_minutes=30. get_latest serves the
                      cached snapshot. no IBM contact.
- cache age > 30 min  get_latest attempts a fresh fetch. on success the new
                      snapshot replaces the cache and is returned. on failure
                      (IBM unreachable, 5xx, network error) the previous
                      stale cached snapshot is returned with a UserWarning of
                      the form "CalibrationHub: fresh fetch for {backend}
                      failed (...); serving stale cache (age N min)".
- fetch()             always bypasses cache, always performs a fresh vendor
                      call. on failure it raises, with no stale fallback. use
                      it for explicit pre-experiment freshness guarantees.
- stale-fallback age  no upper bound inside the hub. callers needing a hard
                      floor, a demo harness that refuses to launch on
                      >24h-old calibration for instance, must enforce it
                      themselves by reading provider.timestamp and comparing
                      to datetime.now(timezone.utc).
```

The 30-min TTL is a small fraction of IBM Heron-class devices' ~12h calibration cadence on
Fez/Torino/Marrakesh/Kingston: long enough to amortise IBM API traffic across multiple
compilations of the same circuit, short enough to catch event-driven recalibrations within ~30 min
of IBM publishing them.

### Coverage improvement vs v0.4 fixture path

`LiveCalibrationProvider` returns snapshots with the full property surface IBM exposes. For
ibm_fez specifically:

```
- v0.4 fixture        hand-fetched 2026-03-14. 156 qubit_properties (T1, T2,
                      readout_error_0to1, readout_error_1to0,
                      frequency=None) plus 352 gate_properties, 2-qubit ECR
                      errors per coupling only.
- v0.5 live fetch     the same 156 qubit_properties plus IBM-specific fields
                      (prob_meas0_prep1, prob_meas1_prep0, readout_length)
                      plus 1796 gate_properties, ~5x, adding per-basis-gate
                      single-qubit error rates for id, sx, rz, x.
```

The added 1444 entries are per-basis-gate single-qubit error rates that v0.4's fixture-based path
did not capture. The practical effect on chain selection is small, single-qubit errors are
typically much smaller than 2-qubit, but the data is now complete.

### Field-format reconciliation

```
- disk cache JSON     dual-format. legacy readout_error_0to1 /
                      readout_error_1to0 aliases and modern
                      prob_meas1_prep0 / prob_meas0_prep1 fields are both
                      present per qubit. gate parameters are written both
                      flat (gate_error: ...) and nested under
                      parameters: {...}.
- _provider_to_dict() the snapshot it materialises for QBCalibrationLayout
                      uses the legacy field-name convention internally,
                      because qb-compiler's BackendProperties dataclass keeps
                      only the legacy fields after parsing.
                      QBCalibrationLayout consumes via the nested
                      parameters.gate_error path, which _provider_to_dict()
                      emits. verified working.
```

### Benchmarks (re-run 2026-04-26)

v0.5's layout-selection algorithm was benchmarked against the v0.4 static-fixture path and against
Qiskit `optimization_level=3` on a fixed circuit set on IBM Fez calibration data. n=30 random
seeds per circuit, paired Wilcoxon signed-rank with Bonferroni correction across 3 comparisons per
circuit, classical noise-aware fidelity scoring, no QPU execution. The QPU companion is deferred
to v0.5.1.

Circuit set: GHZ-{4,8,12}, QAOA-8 ring p={1,2}, UCCSD-H4 4e4o, HEA-{8,12} d=4.

**Headline finding: v0.5 is workload-dependent, not uniformly better.**

| Workload class | v0.5 vs v0.4 fixture | v0.5 vs Qiskit opt=3 |
|---|---|---|
| Ring QAOA (sparse 1q, dense 2q) | **+4 to +4 % median fid (p<0.05)** | **+5 to +14 % median fid (p<0.05)** |
| GHZ (mostly 2q) | tied | mixed (1 win at 12q, 2 losses at 4q/8q) |
| UCCSD / HEA (dense 1q + 2q) | **-5 to -7 % median fid (p<0.0001)** | **-3 to -6 % median fid (p<0.0001)** |

**Tally for v0.5 vs Qiskit opt=3:** 3 wins, 5 losses, 0 ties (8 circuits).
**Tally for v0.5 vs v0.4:** 2 wins, 3 losses, 3 ties (8 circuits).

**Interpretation:** the added single-qubit gate-error data in v0.5 appears to distort
qb-compiler's chain-scoring on dense-single-qubit workloads (UCCSD, HEA), and that distortion
costs more than the QAOA-side gains on most circuit classes. An algorithm-level retune of the
chain-scoring weights between single-qubit and 2-qubit error contributions is scheduled for
v0.5.1; the goal is uniformly equal-or-better-than-v0.4 across all circuit classes.

**Practical guidance for v0.5 callers:**
- QAOA-style workloads: use `LiveCalibrationProvider`, the v0.5 default.
- Dense-single-qubit workloads (UCCSD, HEA, generic VQE ansatz): use `calibration_path=...` with
  the v0.4-style fixture format until v0.5.1 ships the algorithm fix. The live data path is
  correct; the chain-scoring algorithm using it is not yet tuned for this workload class.

Full results: `QubitBoost-internal experiments/qb_compiler_v0_5_benchmarks/results/`.

### README claim correction (line 222)

The wording "calibration-aware layout selection that matches or exceeds Qiskit's default on
hardware-validated benchmarks" is workload-dependent under v0.5: 5 of 8 circuits regress vs Qiskit
opt=3 in the benchmark above. Recommended replacement wording on the README:

> "calibration-aware layout selection that matches or exceeds Qiskit's
> default on QAOA-style hardware workloads. Performance is workload-
> dependent; see CHANGELOG v0.5.0 for the full benchmark table including
> circuit classes where qb-compiler currently underperforms (UCCSD-style
> chemistry ansatzes and dense hardware-efficient ansatzes)."

```
ADDED
- calibration_provider qb_transpile(..., calibration_provider=...) accepts any
                      CalibrationProvider instance directly, including the
                      live one. previously only calibration_path and
                      calibration_data were supported.
- _provider_to_dict   materialises a provider's snapshot into the calibration
                      dict QBCalibrationLayout consumes, so the live provider
                      can drive the layout pass without bespoke wiring.
- account=            LiveCalibrationProvider(..., account="...") so external
                      users can pass their saved-credential profile name.
                      defaults to "qubitboost_cloud" for backward
                      compatibility.

CHANGED
- refresh()           LiveCalibrationProvider.refresh() calls hub.fetch()
                      directly to bypass the cache TTL. previously it called
                      hub.get_latest(), which silently served cached data
                      inside the TTL window, contradicting the docstring's
                      "force re-fetch" promise.
- cache_ttl_minutes   propagated down to the hub LiveCalibrationProvider
                      constructs, so both layers agree on freshness. v0.5 dev
                      versions briefly defaulted LiveCalibrationProvider to
                      30 min while the underlying hub defaulted to 60. fixed.
- ImportError         LiveCalibrationProvider no longer raises it when
                      qubitboost-sdk>=2.6 is installed. earlier versions
                      pointed at qubitboost_sdk.calibration.CalibrationHub,
                      which did not exist; v2.6 of the SDK ships that module.

HONEST DISCLOSURE ON PRIOR VERSIONS
- v0.1-v0.4           the "calibration-aware" claims operated on real IBM
                      backend properties (audit at QubitBoost-internal
                      sales/QB_COMPILER_FIXTURE_PROVENANCE.md), but the
                      shipped fixture files carried 2-qubit gate errors only
                      and dropped per-basis-gate single-qubit error data.
                      from v0.5 the live fetch via CalibrationHub provides
                      the full property surface. for chain selection the
                      practical impact of the prior partial coverage was
                      small, single-qubit errors are typically much smaller
                      than 2-qubit errors, but v0.5 closes the gap.
- README claim        "Calibration data can be loaded from local JSON files
                      or fetched from vendor APIs" was incorrect on v0.4 and
                      earlier: the vendor-API path raised ImportError. it is
                      correct on v0.5 with pip install
                      qb-compiler[qubitboost].
```

## [0.4.0b1] - 2026-04-22

Beta release. Stim-validated only, no hardware runs yet. API may shift.

```
ADDED
- qb_compiler.ising   first Qiskit-side integration for NVIDIA's
                      Ising-Decoder-SurfaceCode-1 model family, released
                      2026-04-14. converts rotated-surface-code memory
                      experiments (Qiskit or stim) into the 4-channel
                      (B, 4, T, D, D) float32 tensor the pretrained decoder
                      consumes. public API: SurfaceCodePatchSpec,
                      build_ising_tensor, PyMatchingDecoder (MWPM baseline),
                      IsingDecoderWrapper (pre-decoder plus residual-MWPM
                      chain; users bring their own gated-HF weights and
                      NVIDIA's Apache-2.0 model definition, qb-compiler does
                      not vendor NVIDIA code or weights),
                      evaluate_logical_error_rate harness. install
                      qb-compiler[ising] for the PyMatching baseline,
                      qb-compiler[ising-nvidia] to add torch + safetensors
                      for the NVIDIA pre-decoder. see
                      src/qb_compiler/ising/README.md.
- benchmark harness   benchmarks/ising/run_pymatching_sweep.py sweeps
                      (distance, rounds, p_error, basis) to establish the
                      baseline any pre-decoder must beat.
- extras              ising, ising-nvidia.
```

## [0.3.0] - 2026-04-16

```
ADDED
- qiskit 2.x          compatibility. the qiskit dependency widens to
                      >=1.0,<3.0, and CI runs the suite against both Qiskit
                      1.4 and Qiskit 2.0 in matrix.
- QBCalibrationLayoutPlugin
                      a proper qiskit.transpiler.layout stage plugin. invoke
                      via generate_preset_pass_manager(
                      layout_method="qb_calibration") with the
                      QB_CALIBRATION_PATH env var set. discoverable through
                      Qiskit's entry-point system.

CHANGED
- qb_transpile()      injects QBCalibrationLayout into the pass manager's
                      pre_layout stage instead of layout. on Qiskit 2.x the
                      previous approach triggered an ApplyLayout KeyError and
                      silently fell back to stock qiskit.transpile, bypassing
                      calibration-aware layout. the custom pipeline is now
                      the primary code path on both Qiskit versions.
- QBTranspilerPlugin  entry-point group corrected from the non-existent
                      qiskit.transpiler.stage to qiskit.transpiler.layout,
                      now pointing at QBCalibrationLayoutPlugin. the plugin
                      was previously undiscoverable via Qiskit's loader.

DEPRECATED
- get_pass_manager()  QBTranspilerPlugin.get_pass_manager(
                      calibration_data=...) emits a DeprecationWarning and
                      will be removed in 0.4.0. migrate to
                      generate_preset_pass_manager(
                      layout_method="qb_calibration") with
                      QB_CALIBRATION_PATH set, or call qb_transpile()
                      directly.

FIXED
- ci.yml              triggers on master as well as main. the repo's default
                      branch is master, so the workflow had been dormant.
- CI install          the phantom [qiskit] optional-dependency extra removed
                      from the install commands. it did not exist in
                      pyproject.toml and was silently ignored.
```

## [0.1.0] - 2026-03-13

```
ADDED
- core IR             QBCircuit, QBDag, QBGate, QBMeasure, QBBarrier.
- converters          Qiskit and OpenQASM 2.0.
- CalibrationMapper   VF2-based calibration-weighted qubit placement.
- NoiseAwareRouter    Dijkstra shortest-error-path SWAP routing.
- NoiseAwareScheduler ALAP scheduling with T1/T2 urgency scoring.
- GateDecomposition   native basis decomposition. IBM ECR/RZ/SX/X, Rigetti
                      CZ/RX/RZ, IonQ MS/GPI/GPI2, IQM CZ/PRX.
- ErrorBudgetEstimator
                      pre-execution fidelity prediction.
- T1 asymmetry        readout-scaled penalty for qubits with high |1> decay.
- temporal correlation
                      Pearson correlation across calibration snapshots.
- calibration         StaticCalibrationProvider, CachedCalibrationProvider,
                      BackendProperties.
- noise modelling     EmpiricalNoiseModel, FidelityEstimator.
- backends            IBM Heron, Rigetti Ankaa, IonQ Aria/Forte, IQM
                      Garnet/Emerald.
- cost estimation     with vendor pricing.
- qiskit plugin       QBCalibrationLayout, qb_transpile(), QBPassManager.
- CLI                 qbc compile, qbc info, qbc calibration show.
- optimisation passes gate cancellation and commutation analysis.
- analysis passes     depth and gate count.
- ML phase 2          XGBoost layout predictor. AUC=0.94, 454KB, +5.4%
                      fidelity on GHZ-8.
- ML phase 3          GNN layout predictor. dual-graph GCN, 42KB, +6.5%
                      fidelity on QAOA-8.
- ML phase 4          RL SWAP router. PPO actor-critic, 190KB,
                      calibration-aware routing.
- ML infrastructure   data generator, feature extraction, model training
                      scripts.
- tests               461, covering all passes, IR, calibration, backends and
                      the ML pipeline.
- CI/CD               GitHub Actions for lint, typecheck and the test matrix,
                      Python 3.10-3.12.
- examples            10 scripts demonstrating key features.
- benchmarks          comparing all ML phases.
```
