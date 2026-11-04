# Optional PRIMAL adapter

`primal_weighted.cpp` is the weighted adapter for the external PRIMAL PSM engine,
derived from upstream commit e6de894b0ae08f5ceeb7ebd94eb6fc6747bccc43. It retains
its GPL-3.0-only license and attribution. The upstream engine and compiled
libraries are not bundled here. This adapter was not used for the paper's fits.

To use `pb.cpl.PrimalCPL`, build a library exporting `WeightedSparseSVM_api`
against a compatible external PRIMAL/Eigen checkout, then supply its path
through `library_path` or `CPL_PRIMAL_LIBRARY`. Ordinary CPL imports and tests
do not require this library. The native worker runs in a separate process.
