# Cryodaq test scripts

## Description

These scripts check the `cryodaq` client: that it keeps to its layer boundaries, that its platform
maps identify a system and enumerate what it has, and that every semantic name it offers reaches the
register, command or process its map says it does. None of them needs hardware.

They follow the convention of the [core test scripts](../core/README.md): each is a standalone
executable that prints one `ok` or `FAIL` line per check and exits non-zero if any check failed.

## Test scripts

### check_boundaries.py

This script checks the layer boundaries of [cryodaq](../../python/cryodaq). Most checks read the
package as source; one reads what it carries that is not source, two run it, one reads the pysmurf
client, and the rest are the script's own selftests. None needs rogue or a CryoDet package, so this runs anywhere Python does.

The rules the source checks enforce — the first is that there is a package to read at all, and
the second covers the two import rules below it:

* **Import direction** — nothing under `cryodaq` imports `pysmurf`, `smurf` or `sodetlib`: the
  readout core never imports an application. The client reaches the platform layer through the
  `cryodaq.platform` package rather than one of its map modules.
* **The maps import no rogue** — a map is data, and the lookup over it is arithmetic on strings.
  A map module that reached for a tree would be doing the client's work in the wrong layer.
* **Rogue is imported only where a session opens or a server runs** — elsewhere in the package a
  `pyrogue`/`rogue` import sits inside a function body, so the package imports where rogue is not
  installed; a module-level one, under a `try` or not, is reported. The one module exempt is the
  server-side `ApplicationConfig` device, which exists only where a server runs and is imported by a
  root rather than by the package.
* **No application names** — `is_rfsoc`, `tes`, `bias_group` and `pA_per_phi0` appear nowhere under
  `cryodaq`. Which detectors are wired where belongs to the application above it, and branching on
  platform identity is what a per-platform map exists to avoid.
* **Every tool call goes through the seam** — the shelf-manager tools the server launcher wraps are
  run by one function, the one a check replays through; a `subprocess` anywhere else in the package is a
  tool call the replay cannot see.
* **Register paths only in `cryodaq.platform`** — a rogue register path appears only in the platform
  maps. This is the firmware/software boundary: it is what "the client does not know the register
  map" means mechanically.

A further check applies that last rule to everything the package carries that is *not* source. The
rule is enforced by reading string constants out of modules, so a register map shipped as data would
satisfy it without being subject to it — and a register map is exactly the kind of thing that is
easier to ship as data. Every non-source file outside the platform package is therefore read as text
and held to the same rule; a file that is not UTF-8 text cannot be read for paths, so it is reported
rather than passed over — the package ships no such file today, and one appearing would be the one
way to carry a path this check cannot see.

A further source check watches a different seam: the null publisher a session falls back to takes the
same parameter *names* as pysmurf's real `Publisher`, compared by parsing both. A caller that passes
them by keyword — sodetlib does — would get a `TypeError` from a stand-in that renamed them, so the
names are interface and not detail. It reads source because this script runs where pysmurf's own
plotting dependencies are not installed.

The two that run the package watch the same boundary from the other side: importing it, resolving an
endpoint, building the capture paths and looking up a map all work with nothing installed, and
`connect` judges every argument it can judge without a tree — a target that does not parse, a
platform no map goes by — before it reaches for rogue. The request deadline is not one of them: its
range belongs to the transport, so rogue refuses an unusable one and this client does not check it
twice. Both hold wherever this runs; where rogue is absent, as in CI, they also show that the package
does not quietly need it.

The selftest runs the source rules over a synthetic package that breaks each of them and fails if any
rule passes it. A boundary check that cannot fail is not evidence.

**One rogue stack in the pysmurf client.** The one check that reads `python/pysmurf/client` holds
it to how the client is built: it connects through `cryodaq.connect` and reaches every register
through its session, so no client module imports `pyrogue` or `rogue` outside a function body -- not
at module level, not guarded by a `try`, not under an `if`, not in a class body -- and nothing
constructs a `VirtualClient` except the shelf-manager monitor, in the one method the check names. That monitor is a different server with no platform map, and until it
has one it is reached the old way, inside the function that opens it. A second selftest writes eleven
shapes of second stack into a synthetic client -- imports in every position, a client built by
attribute, by bare name, under an import alias, through a variable, at module level and in another
class's `__init__` -- and requires each to be reported and the allowed site not to be.

**What these gates do not enforce: a raw register path in a client accessor.** `check_catalog_resolves.py`
reads the client's semantic-name calls without refusing a raw one. That the client builds no register
path is a *measurement* of the tree as it stands, not a gate on the next accessor someone writes. The
gate is deliberately not here: `_caget`/`_caput` must keep accepting a raw path until sodetlib's
remaining sites have moved (`docs/sodetlib_changes_required.md`), so a check today would start life
with exemptions. Until then, a raw path in a client accessor is caught by review, and this paragraph is
what says so.

### check_platform_map.py

This script checks what the platform layer decides: which platform a system is, and which indices of
an indexed scope a tree has. Both are answered from values the caller supplies, so both are checked
without building a tree — it needs no rogue and runs in a second.

* **Identification** — a platform is the firmware it runs. Each map lists the firmware image names it
  covers, the name is taken from the build stamp, and firmware matching no map is refused quoting what
  it read and listing what is known. A system whose firmware cannot say what it is — an emulated
  register space reads as zeros — is refused too, and its platform is named instead. That is a lookup
  by name rather than a second way through identification: the two are separate functions, and the
  checks hold them apart by asserting that identification only ever reads the tree.
* **Name syntax** — a name that carries whitespace, at either end, is not a name: every character
  belongs to it, and one that did not would be formatted into a register path.
* **Scope enumeration** — gapped, sparse, empty and full index ranges. A firmware mask may leave an
  index out and keep a higher one, so a gap does not end a scope: collapsing one silently drops real
  hardware out of every name listing and witness that follows.
* **Caching a parse does not share its indices** — a name parses to the same answer every time, so the
  answer is kept; what a cache risks is handing two callers the same dictionary, where one of them
  changing it would corrupt what the other reads. A malformed name is also required to keep failing
  rather than being answered from a cached exception.
* **What the maps share** — the platforms of one generation share every register they can, and differ
  only by the hardware one of them does not carry: a name in both maps means the same register in
  both, and none is offered by the platform with fewer devices and not by the other. No two claim the
  same firmware.
* **A platform offers no name it cannot resolve** — every pattern fills to a path with no placeholder
  left, and every scope a pattern carries is one that platform declares. A name whose scope belongs to
  another platform's map would otherwise raise on its first call rather than at import.

### check_catalog_resolves.py

This script checks the register names against the firmware itself: every name is resolved through the
platform layer — the same lookup a running client does — and every resulting path is looked up in a
dump of the nodes a firmware package defines. The map is the contract between firmware and software,
so an entry that has drifted fails a build here instead of a night on a crate. It reads its dumps out
of the repository, so it needs nothing installed and runs where rogue is absent.

The names the client reaches are read from its source with `ast` rather than from a table beside it.
The accessors are hand-written, so the name each one resolves is in the call; a table of them would be
a second description of the same code, and the failure it invites is the table going stale while both
it and the code still pass. The reader refuses a file it cannot recognise at all, so a parser that
stopped matching fails here rather than quietly checking nothing.

* **Each platform offers only names its firmware has** — every name in a platform's map has to reach
  a register on that platform. This is the same assertion for both rather than a special case for
  one: a map is a statement of what a platform has, so a platform whose converters share the FPGA's
  die does not offer the front-end names at all, and asking for one is an unresolved name rather than
  a path that reaches nothing. Excluded are the tuning processes and the server's own configuration
  procedure, whose nodes the *server* attaches: a dump records what a firmware package defines, so
  those are absent from one by construction and their absence would say nothing.
* **The platforms differ by the hardware one lacks** — which names are carrier-only is *derived* from
  the two maps, not listed in this file, and then required to hold against the firmware: each must
  resolve on the carrier and not on the other. Both directions are asserted, because two maps
  offering the same names would make every comparison here vacuous, and a name offered by the
  platform with fewer devices and not by the carrier would mean the sharing is backwards.
* **The two dumps are different trees** — asserted directly, and asserted to differ by the per-bay
  front end rather than merely to differ, because a comparison of a tree against itself would pass
  every check above and prove nothing.
* **The client reaches only names the map resolves** — the names are read out of the client's own
  accessor calls, so what is checked is the code rather than a description of it, and a name that does
  not resolve is a method that raises the first time it is called. Every module under the client
  package is read — a wait in the tuning code or a poll in the utilities goes through the same helpers
  as an accessor — and `_wait_for` counts as a read. Only this direction fails: the map deliberately
  carries names no accessor reaches, because the operations use those directly.
* **The client writes no register the firmware makes read-only** — whether a register may be written
  is the firmware's statement, in the access mode it declares, so it is read from the dump rather than
  from anything describing the dump. The tree refuses such a write at run time on a good day; this is
  for the day it does not.
* **The map declares the kind the firmware declares** — a name the map calls a value is a value in the
  firmware, and a command a command. Resolution cannot catch this: the path is right and the node is
  there, so a value that is really a command surfaces only when something tries to write what has to
  be called. Rogue writes a command out as a write-only `int`, which is what makes it checkable from a
  dump; only that shape is judged, and the nodes it cannot tell apart are left alone rather than
  guessed at.
* **The legacy table holds exactly the names only deprecated accessors reach** — each platform map
  is two tables: `REGISTERS`, the core, and `LEGACY`, the names that leave with the compatibility
  layer's deprecated methods. Which table a name belongs in is decided by who reaches it, read from the
  same accessor scan with the `_scheduled_for_removal` mark on each method: a name a live method reaches
  may not be legacy, a name only marked methods reach may not be core, and no name may be in both.
  The `PlatformMap` itself holds the union and does not tell the tables apart -- the split lives in
  the platform modules and is checked there -- so that deleting the methods deletes their names and
  nothing else.

The dumps under `fixtures/` are pruned: a full one is some nine megabytes, almost all of it the
per-channel registers of eight bands. A row is kept when the device it sits in is one a name reaches,
with every index of that device retained, so both generations can still be told apart. They are
rebuilt by `prune_fixtures.py` from full dumps that `validate_client_emulated.py --dump-tree` writes
(its header gives the three commands); it records their provenance beside them and refuses to write a
pair that resolves differently from the full dumps — a pruned fixture that changed an answer would be
a smaller tree that happens to pass. Rerun it after any map change that reaches a new device.

The pruned dumps are the fallback that keeps the check meaningful on a fork's pull request, where no
token is available. Checking a *released* package is a second mode, `--package-dump`, run by the
`test-server` job: it downloads the release asset, builds a tree from it with
`dump_released_tree.py` (which needs rogue, hence that job rather than this one), and resolves the map
against it. Currently **v2.5.1**, the version deployed on the reference crate; all **182** names under
the firmware's own tree resolve against it.

The two modes ask different questions and the difference matters. A dump built from a package has no
**server-added subtrees** — `SmurfProcessor`, the two stream writers, `SmurfApplication`, the capture
receivers, `setDefaults` and `Ready` are all attached by `cryodaq.server.ReadoutRoot` at start-up, so a
package has never heard of them. `--package-dump` therefore excludes those names and requires every
name under `AMCc.FpgaTopLevel` to resolve. Without that distinction the released-package run reports
about 54 false absences and a real one would be lost among them. `SERVER_ADDED_SUBTREES` names them,
and a selftest case asserts the exclusion covers exactly those subtrees and nothing under
`FpgaTopLevel` — a rule that grew to cover the firmware tree would excuse the absences it exists to
find.

What neither mode shows is that the names match every release, rather than the one checked. The map
claims a firmware *family* (`TAGS = ('MicrowaveMuxBpEthGen2',)`) and not a version range, so
"supported" is not yet a checkable statement; recording a range is the prerequisite for widening this.

### check_sodetlib_contract.py

This script checks that the client still offers everything sodetlib calls on it.

sodetlib drives this client from another repository and another organisation, so its use of the client
cannot be found by reading this one. A refactor here can remove a method nothing here calls and break an
observatory's analysis code, with nothing failing until someone runs it — so the surface sodetlib depends
on is frozen in `sodetlib_contract.json` and checked on every build.

What the freezing buys is that a removal becomes a **decision**. A name dropped from the contract appears
in a diff with a commit message saying why; a name dropped without touching the contract fails here. That
asymmetry is the point: it is easy to remove something by accident and hard to remove it deliberately
without noticing.

* **Every public name sodetlib calls is still offered** — 71 of them, measured from sodetlib rather than
  listed by hand. The check does not judge whether a removal is right, only that the contract was edited
  to say so.
* **Every private name it reaches is still there** — 14 underscore-prefixed attributes and methods, with a
  weaker promise: these are not interface and may go, but going needs the matching sodetlib change and
  this entry removed. Recording them is also how the list of what sodetlib has to stop using exists at
  all, rather than being rediscovered each time.
* **The contract names nothing the client never had** — an entry the client does not define means the
  measurement read something else, most likely a helper sodetlib defines itself, which would quietly
  weaken every assertion above. One such name is recorded as *not ours* and required to stay that way.
* **A deliberately dropped name stays dropped, with a reason** — so the dropped list cannot silently stop
  describing anything. What sodetlib has to change at each site that used a dropped name, and the one
  site that needs a new pysmurf operation first, is written up in `docs/sodetlib_changes_required.md`.

The surface is read from source with `ast`, as the union of the client's mixins, because `SmurfControl` is
assembled from eight of them and no single class holds it. Reading source rather than importing is what
lets this run on the bare runner beside the other checks here, where the client's plotting stack is absent.

Selftest cases drive each check with input it must refuse, including a client whose mixins cannot be
read at all — a contract check that passes by finding nothing is worse than none.

### check_launch.py

This script checks what the server launcher decides when it is given a crate slot rather than an
address. The shelf-manager tools are replayed from one recorded transcript per slot
(`fixtures/ipmi/slot<N>.txt`: each command, what the tool printed, its exit status; `replay.py`
answers from them, standing in for the one function that runs a tool here and as the tools
themselves, on PATH, for the entry-point check in `validate_client_emulated.py`). Two slots were recorded from a live crate: a
carrier whose controller answers everything, and a bench board with no controller. It imports the
server package, so it runs where the server's dependencies are (CI's server job).

What it guards: the **parsing** of each tool's output (the crate id's byte order,
the reversed git hash, FRU fields, absent against unknown); the **rules** that turn an inventory into
a command line (address and lane from crate id and slot, the AMC platform's bays, defaults layer and
power monitor from the FRU records, the one package archive or else the one checkout, a given
option and a user's layer kept); and **hardware safety** — nothing is loaded or power-cycled unless
asked for and possible, a board whose controller does not answer is refused by name without
addresses and tolerated with them, and a reboot without a slot is refused. Answers the crate
has not given — an empty bay, a firmware mismatch — are made up and say so.

The launcher is one sequence of eight steps (the module header of `cryodaq/server/_launch.py` lists
them), and the checks follow it: the platform comes from the carrier's record or, where there is
none, from `--platform` — never from a file name — and the two disagreeing is a refusal; a start
that could check an image on disk but names no platform is refused, not skipped. A carrier whose
processor system boots the FPGA (the RFMC carrier, the ZCU208) has its boot image (`*.linux.tar.gz`)
checked and loaded over SSH to that processor, with or without a crate. Those checks make up the
board during a load — the version block read through its register bridge, `scp`, `ssh`, `ping` —
since no load has been recorded, and guard the order that keeps a half-copied image from being
booted: the five boot files are copied, checked on the card against what was sent, and only then
rebooted into; the version is read back and a hash that still differs is a refusal; a boot image
with no processor address, or no platform named, is refused rather than skipped, and one whose
transport lacks the FPGA's address is refused before anything is written; `-D` neither reads nor
writes. The processor system's own rules — what a release archive must hold, a copy that did not
arrive whole — are its module's, exercised by every load on hardware, and not repeated here.

What it does not do: compare the launcher with the bash script it replaced. That comparison was run
once, while both existed, and is recorded in the stage report; a test whose expected side is a dead
implementation's output guards nothing once that implementation is gone.

### check_client_glue.py

This script checks the glue between the legacy pysmurf client and its cryodaq session. `SmurfBase`
holds a session; `_caget`, `_caput` and `_wait_for` reach the tree through it. The class bodies are
compiled from source on their own, as the contract check reads them, because importing the client
brings in a plotting stack this job does not have; the session is a stand-in with a real platform map.
The checks: a semantic name resolves through the session; a raw register path is still accepted
(callers outside this repository still spell some — see `docs/sodetlib_changes_required.md`); a name
nothing answers to raises `ValueError` naming it, as it always did; `_wait_for` reads afresh each poll,
raises `TimeoutError` at the bound it was given, and with no bound — `None`, or the `0` that used to
mean the same to rogue — waits forever, a hazard its docstring is required to state, since the one
caller that passes none has always blocked that way; and
the handler that carries the session's `logging` records into `SmurfLogger` maps every level the right
way round, the two numberings running in opposite directions.

### check_client_setup.py

This script checks the client's half of setting a system up, `cryodaq.setup` and the two modules it
composes (`cryodaq.tracking.set_flux_ramp`, `cryodaq.timing.select`/`mode`), over a stand-in session: a
dictionary of values with a real platform map that records every read and write by name. The checks:
setup is gated on the record it writes, not the server's own configured flag (a server started with
`--configure` has raised that before any client's half was applied), and refuses a second run unless
forced, without reading the record it replaces; the server is waited for before its verdict is read,
not made to load its layers again when it reports itself configured unless forced, and a procedure it
fails -- or a timeout waiting on it -- ends the setup with no record; a per-band value is written only
where the configuration names one (the I/Q swaps are the firmware's), the feedback limit in the
register's units (225 kHz is `0x1800` on 512 subbands of 2.4 MHz), and a value a caller supplies in
place of the configuration's is what is written while the record stays the configuration's, and a
resolution read back from a record (JSON, which has no integer keys) sets up exactly as the file's did;
hardware the platform map does not declare is not written (the RFSoC has no attenuators); the flux
ramp takes the values the module's formulas give, `RampMaxCnt` 76799 for 4 kHz among them, selects a
timing rate only when the timing system triggers the ramp, and refuses an unreachable amplitude with
the ramp off;
a timing mode selected is the mode read back on both the AMC carrier (clock chips written) and the
RFSoC (none), slot 2 cannot take backplane timing, and an unknown mode is refused; the application's
steps run after every readout write and before the record, and one that raises leaves no record.

### check_session_writes.py

This script checks the one rule a write through the session keeps: a value the register can hold is
written whatever Python or NumPy type it arrives in, and one it cannot hold exactly is refused rather
than rounded or wrapped (an integer past 53 bits to a float register included). rogue writes a register only from its own Python type (an integer register
refuses a float, even a whole one, and a NumPy integer; an array register an array of another dtype; a
list-valued server variable an array), and the session converts from the register's declared type --
the one thing a client can see of a register over the link. The conversion rules run without NumPy or
rogue (CI's client job); with NumPy the array rules run too; with rogue the converted values are
written to real registers of each shape over a VirtualClient and read back, and the raw values rogue
refuses are shown to be refused, so that the conversion is seen to be needed (CI's server job).

### check_config_resolves.py

This script checks `cryodaq.config` and the session's record/reattach path, with synthetic fixtures
under `fixtures/config/` — three layers whose keys mean nothing, a flat file written to equal their
resolution, and the expected result as JSON — so what is proven is the machinery and not any
application's schema. The checks: the layers resolve to the committed result; the flat equivalent
gives the same values and the same hash; every leaf names the layer and the line that set it, and
nothing else has provenance; a default mapping sits under everything; the application's `validate`
sees the merged values and its answer is the result; and each fault the layering can have — a loop
in `inherit:`, an unreadable or unparsable layer, one that is not a mapping, an `inherit` that is not
one path (a list of parents included) — is refused naming the file and, where there is one, the key. The
configuration-record checks: a write is atomic (a rename that fails leaves the old record and no
temporary behind), a record round-trips with its dated copy, a corrupt one is refused naming the
file. Then, over a stand-in tree with the firmware, application, description and witness registers,
a real `Session` records and reads back: `record_config` writes the server's `ApplicationConfig` nodes and
the file, `resolved_config` answers from the server alone, and a server that has restarted — or has
no `ApplicationConfig` node — answers `None` whatever the file on disk says, since a restarted server is one
to configure again, not one to trust a cache about.

The selftest points each check at a fixture set with one thing wrong — a wrong expected result, a flat
file that differs, a marker that lies about its layer, a leaf without provenance, a line off by one,
a shallow merge, a write that leaves half a file, a reattach that falls back to the file on disk — and
requires the complaint to name that thing.

Needs PyYAML, which the CI job installs as the client's one dependency before the first check.

### check_offload_card.py

Drives the PCIe offload card's RSSI lane through `cryodaq.server.OffloadCard` over an emulated memory,
with the card firmware's register map from a smurf-pcie package (`--smurf-pcie`, a release ZIP from
`slaclab/smurf-pcie` or a checkout's `firmware/python`) bound to it as the server binds it — attached,
never started. Six checks: a lane never pointed at a
carrier is refused by name when no address is given; an opened lane carries what the carrier needs
(keep-alive on, connection opened, the address and both ports on both clients, a MAC and IP given to a
lane that had none) and `restart()` closes and reopens it, exit closes it and keeps the address; the
Ethernet case closes the lanes at the carrier and no other; a lane the card remembers is reused when no
address is given; a lane that never connects is refused within the bound; and nothing of the card runs —
its root is never started (the firmware package's one idle helper thread is the only one alive while a
lane is open, and none is after it is closed). The fields of a shared
register word the lane does not own (`Mode`, `HeaderChksumEn`) are set first and must read back unchanged.
Needs rogue, so the `test-server` job runs it over the public v3.3.1 release.

### validate_client_emulated.py

This script drives a `cryodaq` session against an emulated firmware tree.

It composes the server ([pysmurf.core.server](../../python/pysmurf/core/server.py)) over an
emulated transport and a CryoDet package — a checkout with `--cryo-det`, or a pyrogue ZIP with `--zip` — serves it on a local port,
and then connects to it with `cryodaq.connect` exactly as a client connects to a deployed server.
There is one route in and it is the real one: no in-process shortcut, so what runs here is the code
that talks to a crate.

The package has to be one whose tuning operations the server attaches rather than the firmware. A
package that defines them itself is refused before a tree exists, and every released package so far
defines them, so a release off the shelf cannot be used here: `--cryo-det` takes a checkout with them
removed and `--zip` a ZIP built from one.

Because an emulated register space reads back zeros, the tree reports no firmware and so has no
platform. The script writes the build stamp of the platform it is building into the emulated memory
before connecting, so that identification runs here the same way it runs against a crate instead of
being handed the answer. Five further checks cover the path around it: a tree with a blank stamp is
refused, a declared platform connects anyway, a platform name that does not exist is refused, a
request deadline does not stop a working session, and a deadline the transport cannot express is
refused — by rogue, which is where that range lives. Each runs one at a time, before the session below
opens: pyrogue caches one client per address and port, so two sessions on one endpoint are one
transport — closing either closes both — and the client takes one deadline, whichever connected last.

The checks over that session cover the map against the tree (every name the map offers
resolves; each node is the kind the map declares; the twenty contract names are present on every band;
the witness registers read back; the indexed scopes are the ones this tree has) and the session itself
(what the server says it is; read and write by name, whole and by array index; a name the tree declares
read-only refused, and the value read back to show the refusal was the only thing that stopped it; a
value changed on the tree underneath the session seen by the next read, which is what every bounded
wait rests on; a command; a process under a bounded wait; the whole tree still reachable through
`session.root`; a wrong name and a wrong kind each refused with an exception that says which; a
configuration recorded to the server's own `ApplicationConfig` device and read back from it with the file
on disk gone, which is where the description names are shown to reach real nodes; a
session a program never closed still letting the interpreter exit, which is checked in a child process
because what it asserts is an exit). The
per-band ones work on a band
the session reports rather than on band 0: a tree whose bands start higher is legal, and the run's
header line records which band was used.

The session the checks use finds a configured server, and the flag that says so is set on the tree
directly rather than through the client — the server owns that value and a client is refused it, the
same reason the build stamp goes in underneath the register too.

Run it once per platform, named with `--platform` (the AMC carrier by default). The RFSoC firmware's
own package is a subclass of this one that does nothing but default `isRFSOC` on, so `--platform rfsoc`
builds that tree from the same package without needing its repository on the path; what the flag changes is the JESD and
signal-generator configuration, which is why that platform has no RF front end and no serial links to
one. Both are bay-indexed even so — the acquisition mux is per-bay on either, so what differs is what
sits *inside* a bay. The scope check names what each platform is expected to have and fails if either
changes.

With `--smurf-pcie <release ZIP or checkout's firmware/python>` it also runs `check_offload_card.py`'s
assertions and then the composed-server ones: the PCIe offload card's RSSI lane is open before the
composition reaches the firmware, `RestartRssi` is in the tree and closes and reopens it, and stopping
the root closes it. The card's package goes at the *end* of the path (a smurf-pcie release carries a
`surf` of its own, and the carrier's tree built over that revision has overlapping blocks). Without
the option the check says so and does nothing.

What it cannot show for the RFSoC is that the firmware image names in its map are the ones a real
RFSoC reports — the stamp here is one this script wrote. Only a live read settles that.

It does not show that an operation does anything useful. Emulated memory reads back zeros, so a
tuning process has nothing to find; what is checked is the route from a name to the node, and from a
failure to an exception that names what could not be resolved.
