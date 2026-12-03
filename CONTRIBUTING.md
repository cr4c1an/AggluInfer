# Contributing

Please explain the workload, model layout, precision and extra overhead of a proposed optimization. Keep correctness fixes separate from workload-reduction claims.

Run the offline CMake/CTest checks, Python tool tests and `python tools/check_release.py` before submitting changes. Use synthetic examples unless you have permission to redistribute a dataset. Do not commit device addresses, SDKs, model weights, credentials or raw device logs.

Performance reports should distinguish natural generation from fixed-sequence replay, include actual processed work, and count drafting, verification and rollback. A reduction in output length is not by itself a faster implementation. No claim of general language coverage should be made from one source-language rule set.

Preserve third-party copyright and license notices. Changes are contributed under the applicable repository/file license.
