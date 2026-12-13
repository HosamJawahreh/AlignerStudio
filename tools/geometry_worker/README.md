# AlignerStudio.GeometryWorker (geometry3Sharp)

.NET 8 CLI worker for UX-2R reconstruction benchmarks.

## Build

```bash
export PATH="$HOME/.dotnet:$PATH"
dotnet build -c Release tools/geometry_worker/AlignerStudio.GeometryWorker
```

## Ops

| Op | Purpose |
|---|---|
| `ping` | Health check |
| `pwn_mc` | Point-set Fast Winding Number + Marching Cubes |
| `sdf_mc` | MeshSignedDistanceGrid + Marching Cubes |
| `cleanup` | Component filter + optional smooth/remesh |

Protocol: JSON file in / JSON file out. All outputs are `presentationOnly=true`.

Invoked from Python via `engines.reconstruction.worker_client.call_worker`.
