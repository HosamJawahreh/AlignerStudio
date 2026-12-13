using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Serialization;
using g3;
using gs;

namespace AlignerStudio.GeometryWorker;

/// <summary>
/// Narrow JSON file-in / file-out geometry worker for UX-2R reconstruction benchmarks.
/// PRESENTATION_ONLY surfaces — does not mutate clinical segmentation records.
/// </summary>
internal static class Program
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        WriteIndented = false,
    };

    private static int Main(string[] args)
    {
        try
        {
            if (args.Length < 2)
            {
                Console.Error.WriteLine("Usage: AlignerStudio.GeometryWorker <input.json> <output.json>");
                return 2;
            }

            var inputPath = args[0];
            var outputPath = args[1];
            var request = JsonSerializer.Deserialize<WorkerRequest>(File.ReadAllText(inputPath), JsonOpts)
                ?? throw new InvalidOperationException("Unable to parse worker request.");

            var sw = Stopwatch.StartNew();
            var peakBefore = GC.GetTotalMemory(false);
            WorkerResponse response = request.Op switch
            {
                "pwn_mc" => ReconstructPwn(request),
                "sdf_mc" => ReconstructSdf(request),
                "cleanup" => CleanupMesh(request),
                "tooth_cad_fair" => ToothCadFair(request),
                "cervical_close" => CervicalClose(request),
                "cervical_stitch" => CervicalStitch(request),
                "gingiva_polish" => GingivaPolish(request),
                "horseshoe_base" => HorseshoeBase(request),
                "ping" => new WorkerResponse { Ok = true, Algorithm = "ping", AlgorithmVersion = WorkerVersion.Version },
                _ => throw new InvalidOperationException($"Unknown op: {request.Op}"),
            };
            sw.Stop();
            response.RuntimeMs = sw.Elapsed.TotalMilliseconds;
            response.PeakRssMb = Process.GetCurrentProcess().WorkingSet64 / (1024.0 * 1024.0);
            response.GcBytesDelta = Math.Max(0, GC.GetTotalMemory(false) - peakBefore);
            response.AlgorithmVersion ??= WorkerVersion.Version;
            response.PresentationOnly = true;
            response.ClinicalSegmentationUnchanged = true;
            response.SourceGeometryUnchanged = true;

            File.WriteAllText(outputPath, JsonSerializer.Serialize(response, JsonOpts));
            return response.Ok ? 0 : 1;
        }
        catch (Exception ex)
        {
            var fail = new WorkerResponse
            {
                Ok = false,
                Error = ex.Message,
                AlgorithmVersion = WorkerVersion.Version,
                PresentationOnly = true,
                ClinicalSegmentationUnchanged = true,
                SourceGeometryUnchanged = true,
            };
            if (args.Length >= 2)
            {
                File.WriteAllText(args[1], JsonSerializer.Serialize(fail, JsonOpts));
            }
            Console.Error.WriteLine(ex);
            return 1;
        }
    }

    private static WorkerResponse ReconstructPwn(WorkerRequest request)
    {
        var verts = request.Vertices ?? throw new InvalidOperationException("vertices required");
        if (verts.Count < 12)
        {
            return Fail("pwn_mc", "Too few vertices for PWN reconstruction.");
        }

        var normals = request.Normals;
        var mesh = BuildPointMesh(verts, normals);
        var spatial = new PointAABBTree3(mesh, true);
        // Build FWN cache (required before FastWindingNumber queries).
        spatial.FastWindingNumber(Vector3d.Zero);

        // Estimate per-point areas for more stable FWN on uneven dental sampling.
        var areas = new double[mesh.MaxVertexID];
        foreach (int vid in mesh.VertexIndices())
        {
            spatial.PointFilterF = i => i != vid;
            int nearest = spatial.FindNearestPoint(mesh.GetVertex(vid));
            spatial.PointFilterF = null;
            double dist = mesh.GetVertex(vid).Distance(mesh.GetVertex(nearest));
            areas[vid] = Math.Max(1e-8, Circle2d.RadiusArea(Math.Max(dist * 0.5, 1e-4)));
        }
        spatial.FWNAreaEstimateF = vid => areas[vid];

        int div = Math.Clamp(request.Params?.CubeDiv ?? 96, 24, 256);
        var mc = new MarchingCubes
        {
            Implicit = new PwnImplicit { Spatial = spatial },
            IsoValue = 0.0,
            CubeSize = Math.Max(spatial.Bounds.MaxDim / div, 1e-4),
            Bounds = spatial.Bounds.Expanded(spatial.Bounds.MaxDim / div * 3.0),
            RootMode = MarchingCubes.RootfindingModes.Bisection,
        };
        mc.Generate();
        var result = PostProcess(mc.Mesh, request.Params);
        return MeshResponse("g3sharp_pwn_mc", result, div);
    }

    private static WorkerResponse ReconstructSdf(WorkerRequest request)
    {
        var verts = request.Vertices ?? throw new InvalidOperationException("vertices required");
        var faces = request.Faces ?? throw new InvalidOperationException("faces required for sdf_mc");
        if (faces.Count < 4)
        {
            return Fail("sdf_mc", "Too few faces for SDF reconstruction.");
        }

        var mesh = BuildIndexedMesh(verts, faces);
        int cells = Math.Clamp(request.Params?.SdfCells ?? 96, 24, 256);
        double cellSize = Math.Max(mesh.CachedBounds.MaxDim / cells, 1e-4);
        var spatial = new DMeshAABBTree3(mesh, true);
        var sdf = new MeshSignedDistanceGrid(mesh, cellSize, spatial)
        {
            ExactBandWidth = 3,
            UseParallel = true,
            NarrowBandMaxDistance = cellSize * 8.0,
            ComputeMode = MeshSignedDistanceGrid.ComputeModes.NarrowBand_SpatialFloodFill,
        };
        sdf.Compute();
        var iso = new DenseGridTrilinearImplicit(sdf.Grid, sdf.GridOrigin, sdf.CellSize);
        var mc = new MarchingCubes
        {
            Implicit = iso,
            IsoValue = 0.0,
            CubeSize = cellSize,
            Bounds = mesh.CachedBounds.Expanded(cellSize * 3.0),
            RootMode = MarchingCubes.RootfindingModes.Bisection,
        };
        mc.Generate();
        var result = PostProcess(mc.Mesh, request.Params);
        return MeshResponse("g3sharp_sdf_mc", result, cells);
    }

    private static WorkerResponse CleanupMesh(WorkerRequest request)
    {
        var verts = request.Vertices ?? throw new InvalidOperationException("vertices required");
        var faces = request.Faces ?? throw new InvalidOperationException("faces required for cleanup");
        var mesh = BuildIndexedMesh(verts, faces);
        var result = PostProcess(mesh, request.Params);
        return MeshResponse("g3sharp_cleanup", result, request.Params?.CubeDiv ?? 0);
    }

    /// <summary>
    /// Presentation CAD fairing for a single tooth crown:
    /// remesh → iterative smooth → project vertices back toward the source tooth surface.
    /// Does not invent roots. Output is PRESENTATION_ONLY / DERIVED_GEOMETRY.
    /// Source mesh coordinates are not mutated (separate derived mesh).
    /// </summary>
    private static WorkerResponse ToothCadFair(WorkerRequest request)
    {
        var verts = request.Vertices ?? throw new InvalidOperationException("vertices required");
        var faces = request.Faces ?? throw new InvalidOperationException("faces required for tooth_cad_fair");
        if (faces.Count < 8)
        {
            return Fail("g3sharp_tooth_cad_fair", "Too few faces for tooth CAD fairing.");
        }

        var source = BuildIndexedMesh(verts, faces);
        int beforeBoundary = CountBoundaryEdges(source);
        var sourceTarget = MeshProjectionTarget.Auto(new DMesh3(source));

        var mesh = new DMesh3(source);
        MeshEditor.RemoveIsolatedTriangles(mesh);
        new MeshEditor(mesh).DisconnectAllBowties(10);
        var components = new MeshConnectedComponents(mesh);
        components.FindConnectedT();
        if (components.Count > 1)
        {
            var largest = MeshConnectedComponents.LargestT(mesh);
            if (largest != null && largest.TriangleCount > 0)
            {
                mesh = largest;
            }
        }

        double targetEdge = request.Params?.RemeshTargetEdgeLength ?? EstimateTargetEdgeLength(
            mesh,
            mesh.TriangleIndices().ToHashSet()
        );
        targetEdge = Math.Clamp(targetEdge, 0.12, 0.55);

        // Adaptive remesh for cleaner CAD topology while projecting toward source.
        try
        {
            var remesh = new Remesher(mesh)
            {
                SmoothSpeedT = 0.25,
                EnableFlips = true,
                EnableCollapses = true,
                EnableSplits = true,
            };
            remesh.SetTargetEdgeLength(targetEdge);
            remesh.SetProjectionTarget(sourceTarget);
            int remeshPasses = Math.Clamp(request.Params?.RemeshPasses ?? 4, 1, 10);
            for (int i = 0; i < remeshPasses; i++)
            {
                remesh.BasicRemeshPass();
            }
        }
        catch
        {
            // Remesh is best-effort; continue with smooth + project.
        }

        int smoothRounds = Math.Clamp(request.Params?.SmoothIterations ?? 8, 0, 24);
        if (smoothRounds > 0)
        {
            var vids = mesh.VertexIndices().ToArray();
            var smoother = new MeshIterativeSmooth(mesh, vids, false)
            {
                Alpha = 0.18,
                Rounds = smoothRounds,
                SmoothType = MeshIterativeSmooth.SmoothTypes.Uniform,
            };
            smoother.Smooth();
        }

        // Snap faired vertices back toward original source surface (patient-specific).
        double blend = Math.Clamp(request.Params?.SourceProjectionBlend ?? 0.85, 0.0, 1.0);
        foreach (int vid in mesh.VertexIndices().ToArray())
        {
            if (!mesh.IsVertex(vid)) continue;
            Vector3d p = mesh.GetVertex(vid);
            Vector3d q = sourceTarget.Project(p);
            mesh.SetVertex(vid, Vector3d.Lerp(p, q, blend));
        }

        // Boundary loop smooth for cleaner cervical rim (presentation).
        try
        {
            var loops = new MeshBoundaryLoops(mesh, true);
            loops.Compute();
            if (loops.Loops != null && loops.Loops.Count > 0)
            {
                var loop = loops.Loops.OrderByDescending(item => item.VertexCount).First();
                if (loop.VertexCount >= 8)
                {
                    var loopSmooth = new MeshLoopSmooth(mesh, loop)
                    {
                        Alpha = 0.35,
                        Rounds = 4,
                    };
                    loopSmooth.Smooth();
                    // Re-project smoothed boundary onto source.
                    foreach (int vid in loop.Vertices)
                    {
                        if (!mesh.IsVertex(vid)) continue;
                        Vector3d p = mesh.GetVertex(vid);
                        Vector3d q = sourceTarget.Project(p);
                        mesh.SetVertex(vid, Vector3d.Lerp(p, q, Math.Max(blend, 0.9)));
                    }
                }
            }
        }
        catch
        {
            // Boundary polish best-effort.
        }

        mesh.CompactInPlace();
        var response = MeshResponse("g3sharp_tooth_cad_fair", mesh, 0);
        response.BoundaryEdgesBefore = beforeBoundary;
        response.BoundaryEdgesAfter = CountBoundaryEdges(mesh);
        response.DerivedTriangleCount = mesh.TriangleCount;
        response.GeometryClassification = "PRESENTATION_ONLY_DERIVED_GEOMETRY";
        return response;
    }

    /// <summary>
    /// Cervical boundary polish + residual closure.
    /// Prefers EdgeLoopRemesher / MeshLoopSmooth / gingiva-projected fill over generic caps.
    /// Does not extrude roots. Fill triangles are PRESENTATION_ONLY / DERIVED_GEOMETRY.
    /// </summary>
    private static WorkerResponse CervicalClose(WorkerRequest request)
    {
        var verts = request.Vertices ?? throw new InvalidOperationException("vertices required");
        var faces = request.Faces ?? throw new InvalidOperationException("faces required for cervical_close");
        if (faces.Count < 4)
        {
            return Fail("g3sharp_cervical_close", "Too few faces for cervical closure.");
        }

        var mesh = BuildIndexedMesh(verts, faces);
        var sourceForProjection = new DMesh3(mesh);
        var sourceTarget = MeshProjectionTarget.Auto(sourceForProjection);
        IProjectionTarget? gingivaTarget = null;
        if (request.GingivaVertices != null && request.GingivaFaces != null && request.GingivaFaces.Count > 0)
        {
            try
            {
                var gingivaMesh = BuildIndexedMesh(request.GingivaVertices, request.GingivaFaces);
                gingivaTarget = MeshProjectionTarget.Auto(gingivaMesh);
            }
            catch
            {
                gingivaTarget = null;
            }
        }
        int beforeBoundary = CountBoundaryEdges(mesh);

        MeshEditor.RemoveIsolatedTriangles(mesh);
        new MeshEditor(mesh).DisconnectAllBowties(10);

        var components = new MeshConnectedComponents(mesh);
        components.FindConnectedT();
        if (components.Count > 1)
        {
            var largest = MeshConnectedComponents.LargestT(mesh);
            if (largest != null && largest.TriangleCount > 0)
            {
                mesh = largest;
            }
        }

        int derivedTris = 0;
        int loopsClosed = 0;
        int minLoopVerts = Math.Max(request.Params?.MinLoopVertices ?? 8, 4);
        int maxLoops = Math.Max(request.Params?.MaxLoops ?? 2, 1);
        var derivedTriangleIds = new HashSet<int>();
        var fillVertexIds = new HashSet<int>();

        for (int pass = 0; pass < maxLoops; pass++)
        {
            var loops = new MeshBoundaryLoops(mesh, true);
            loops.Compute();
            if (loops.Loops == null || loops.Loops.Count == 0) break;
            var loop = loops.Loops.OrderByDescending(item => item.VertexCount).First();
            if (loop.VertexCount < minLoopVerts) break;

            // Boundary-aware remesh + conservative smooth before any fill.
            try
            {
                var loopRemesh = new EdgeLoopRemesher(mesh, loop)
                {
                    LocalSmoothingRings = 1,
                    EnableFlips = true,
                    EnableCollapses = true,
                    EnableSplits = true,
                    EnableSmoothing = true,
                    SmoothSpeedT = 0.35,
                    PreventNormalFlips = true,
                };
                double edgeLen = EstimateLoopEdgeLength(mesh, loop);
                loopRemesh.SetTargetEdgeLength(Math.Clamp(edgeLen, 0.12, 0.45));
                loopRemesh.Precompute();
                for (int k = 0; k < 4; k++)
                {
                    loopRemesh.BasicRemeshPass();
                }
                if (loopRemesh.OutputLoop != null)
                {
                    loop = loopRemesh.OutputLoop;
                }
            }
            catch
            {
                // EdgeLoopRemesher is best-effort.
            }

            try
            {
                var smoother = new MeshLoopSmooth(mesh, loop)
                {
                    Alpha = 0.22,
                    Rounds = 3,
                };
                if (smoother.Validate() == ValidationStatus.Ok)
                {
                    smoother.Smooth();
                }
            }
            catch
            {
            }

            // Project cervical boundary onto observed gingiva when available (no apical extrusion).
            if (gingivaTarget != null)
            {
                try
                {
                    foreach (int vid in loop.Vertices)
                    {
                        if (!mesh.IsVertex(vid)) continue;
                        Vector3d p = mesh.GetVertex(vid);
                        Vector3d q = gingivaTarget.Project(p);
                        if ((q - p).Length <= 1.25)
                        {
                            mesh.SetVertex(vid, Vector3d.Lerp(p, q, 0.55));
                        }
                    }
                }
                catch
                {
                }
            }

            EdgeLoop? live = null;
            try
            {
                live = EdgeLoop.FromVertices(mesh, loop.Vertices, bAutoOrient: true);
            }
            catch
            {
                live = loop;
            }
            if (live == null) break;

            // Only close residual openings — milder fill, then project onto gingiva.
            bool filled = false;
            var smoothFill = new SmoothedHoleFill(mesh, live)
            {
                OffsetDistance = 0.0,
                OffsetDirection = Vector3d.Zero,
                SmoothAlpha = 0.22,
                InitialRemeshPasses = 1,
                RemeshBeforeSmooth = true,
                RemeshAfterSmooth = false,
                EnableLaplacianSmooth = true,
                SmoothSolveIterations = 4,
                ConstrainToHoleInterior = true,
            };
            try
            {
                filled = smoothFill.Apply();
                if (filled && smoothFill.FillTriangles != null)
                {
                    derivedTris += smoothFill.FillTriangles.Length;
                    foreach (int tid in smoothFill.FillTriangles)
                    {
                        if (!mesh.IsTriangle(tid)) continue;
                        derivedTriangleIds.Add(tid);
                        Index3i t = mesh.GetTriangle(tid);
                        fillVertexIds.Add(t.a); fillVertexIds.Add(t.b); fillVertexIds.Add(t.c);
                    }
                    loopsClosed += 1;
                }
            }
            catch
            {
                filled = false;
            }

            if (!filled)
            {
                try
                {
                    var minimal = new MinimalHoleFill(mesh, live)
                    {
                        OptimizeDevelopability = true,
                        OptimizeTriangles = true,
                    };
                    if (minimal.Apply() && minimal.FillTriangles != null)
                    {
                        derivedTris += minimal.FillTriangles.Length;
                        foreach (int tid in minimal.FillTriangles)
                        {
                            if (!mesh.IsTriangle(tid)) continue;
                            derivedTriangleIds.Add(tid);
                            Index3i t = mesh.GetTriangle(tid);
                            fillVertexIds.Add(t.a); fillVertexIds.Add(t.b); fillVertexIds.Add(t.c);
                        }
                        loopsClosed += 1;
                    }
                    else break;
                }
                catch
                {
                    break;
                }
            }
        }

        // Pull fill vertices onto observed gingiva so the cervical base is not a flat disk.
        if (gingivaTarget != null && fillVertexIds.Count > 0)
        {
            foreach (int vid in fillVertexIds)
            {
                if (!mesh.IsVertex(vid)) continue;
                Vector3d p = mesh.GetVertex(vid);
                Vector3d q = gingivaTarget.Project(p);
                if ((q - p).Length <= 2.0)
                {
                    mesh.SetVertex(vid, Vector3d.Lerp(p, q, 0.85));
                }
            }
        }

        if (derivedTriangleIds.Count > 0)
        {
            try
            {
                var liveDerived = derivedTriangleIds.Where(mesh.IsTriangle).ToArray();
                if (liveDerived.Length > 0)
                {
                    double targetLen = EstimateTargetEdgeLength(mesh, liveDerived.ToHashSet());
                    var fillRemesh = new RegionRemesher(mesh, liveDerived)
                    {
                        SmoothSpeedT = 0.4,
                        EnableFlips = true,
                        EnableCollapses = true,
                        EnableSplits = true,
                        PreventNormalFlips = true,
                    };
                    if (gingivaTarget != null)
                    {
                        fillRemesh.SetProjectionTarget(gingivaTarget);
                    }
                    fillRemesh.SetTargetEdgeLength(Math.Clamp(targetLen * 0.9, 0.1, 0.4));
                    for (int k = 0; k < 5; k++)
                    {
                        fillRemesh.BasicRemeshPass();
                    }
                    fillRemesh.BackPropropagate();
                }
            }
            catch
            {
            }

            try
            {
                var seamSeed = derivedTriangleIds.Where(mesh.IsTriangle).ToHashSet();
                var seamArr = ExpandTriangleOneRing(mesh, seamSeed).Where(mesh.IsTriangle).ToArray();
                if (seamArr.Length > 0)
                {
                    double seamLen = EstimateTargetEdgeLength(mesh, seamArr.ToHashSet());
                    var seamRemesh = new RegionRemesher(mesh, seamArr)
                    {
                        SmoothSpeedT = 0.18,
                        EnableFlips = true,
                        EnableCollapses = true,
                        EnableSplits = true,
                        PreventNormalFlips = true,
                    };
                    seamRemesh.SetProjectionTarget(sourceTarget);
                    seamRemesh.SetTargetEdgeLength(Math.Clamp(seamLen, 0.1, 0.5));
                    for (int k = 0; k < 3; k++)
                    {
                        seamRemesh.BasicRemeshPass();
                    }
                    seamRemesh.BackPropropagate();
                }
            }
            catch
            {
            }
        }

        mesh.CompactInPlace();
        int afterBoundary = CountBoundaryEdges(mesh);
        var response = MeshResponse("g3sharp_cervical_close", mesh, loopsClosed);
        response.DerivedTriangleCount = derivedTris;
        response.BoundaryEdgesBefore = beforeBoundary;
        response.BoundaryEdgesAfter = afterBoundary;
        response.LoopsClosed = loopsClosed;
        response.GeometryClassification = "PRESENTATION_ONLY_DERIVED_GEOMETRY";
        response.AlgorithmVersion = WorkerVersion.Version;
        return response;
    }

    /// <summary>
    /// Observed gingiva cleanup: drop noise islands, smooth outer boundary conservatively.
    /// Does not invent gum pads / papillae / sulci.
    /// </summary>
    private static WorkerResponse GingivaPolish(WorkerRequest request)
    {
        var verts = request.Vertices ?? throw new InvalidOperationException("vertices required");
        var faces = request.Faces ?? throw new InvalidOperationException("faces required for gingiva_polish");
        if (faces.Count < 12)
        {
            return Fail("g3sharp_gingiva_polish", "Too few faces for gingiva polish.");
        }

        var mesh = BuildIndexedMesh(verts, faces);
        var sourceTarget = MeshProjectionTarget.Auto(new DMesh3(mesh));
        int beforeBoundary = CountBoundaryEdges(mesh);

        MeshEditor.RemoveIsolatedTriangles(mesh);
        new MeshEditor(mesh).DisconnectAllBowties(8);

        // Keep dominant component + large secondary islands only.
        var components = new MeshConnectedComponents(mesh);
        components.FindConnectedT();
        if (components.Count > 1)
        {
            var ranked = components.Components.OrderByDescending(c => c.Indices.Length).ToList();
            int keepMin = Math.Max(request.Params?.MinComponentTriangles ?? 120, 40);
            var keepTris = new List<int>();
            int largest = ranked[0].Indices.Length;
            foreach (var comp in ranked)
            {
                if (comp.Indices.Length >= keepMin || comp.Indices.Length >= largest / 15)
                {
                    keepTris.AddRange(comp.Indices);
                }
            }
            if (keepTris.Count > 0 && keepTris.Count < mesh.TriangleCount)
            {
                var keep = new HashSet<int>(keepTris);
                var remove = mesh.TriangleIndices().Where(tid => !keep.Contains(tid)).ToArray();
                MeshEditor.RemoveTriangles(mesh, remove, bRemoveIsolatedVerts: true);
            }
        }

        // Smooth only the largest boundary loops (outer scan rim / cervical interface).
        try
        {
            var loops = new MeshBoundaryLoops(mesh, true);
            loops.Compute();
            foreach (var loop in loops.Loops.OrderByDescending(l => l.VertexCount).Take(3))
            {
                if (loop.VertexCount < 12) continue;
                var smoother = new MeshLoopSmooth(mesh, loop)
                {
                    Alpha = 0.16,
                    Rounds = 2,
                };
                if (smoother.Validate() == ValidationStatus.Ok)
                {
                    smoother.Smooth();
                }
            }
        }
        catch
        {
        }

        // Light projection-constrained remesh on a boundary ring only — not global smoothing.
        try
        {
            var loops = new MeshBoundaryLoops(mesh, true);
            loops.Compute();
            var boundaryVids = new HashSet<int>();
            foreach (var loop in loops.Loops.OrderByDescending(l => l.VertexCount).Take(2))
            {
                foreach (int vid in loop.Vertices) boundaryVids.Add(vid);
            }
            var ringTris = new HashSet<int>();
            foreach (int vid in boundaryVids)
            {
                if (!mesh.IsVertex(vid)) continue;
                foreach (int tid in mesh.VtxTrianglesItr(vid))
                {
                    ringTris.Add(tid);
                }
            }
            if (ringTris.Count > 20)
            {
                double targetLen = EstimateTargetEdgeLength(mesh, ringTris);
                var remesh = new RegionRemesher(mesh, ringTris.ToArray())
                {
                    SmoothSpeedT = 0.15,
                    EnableFlips = true,
                    EnableCollapses = true,
                    EnableSplits = true,
                    PreventNormalFlips = true,
                };
                remesh.SetProjectionTarget(sourceTarget);
                remesh.SetTargetEdgeLength(Math.Clamp(targetLen, 0.12, 0.55));
                for (int k = 0; k < 3; k++) remesh.BasicRemeshPass();
                remesh.BackPropropagate();
            }
        }
        catch
        {
        }

        mesh.CompactInPlace();
        int afterBoundary = CountBoundaryEdges(mesh);
        var response = MeshResponse("g3sharp_gingiva_polish", mesh, 0);
        response.BoundaryEdgesBefore = beforeBoundary;
        response.BoundaryEdgesAfter = afterBoundary;
        response.GeometryClassification = "DERIVED_FROM_OBSERVED_SOURCE_GINGIVA";
        response.AlgorithmVersion = WorkerVersion.Version;
        return response;
    }

    private static double EstimateLoopEdgeLength(DMesh3 mesh, EdgeLoop loop)
    {
        double sum = 0;
        int count = 0;
        int n = loop.Vertices.Length;
        for (int i = 0; i < n; i++)
        {
            Vector3d a = mesh.GetVertex(loop.Vertices[i]);
            Vector3d b = mesh.GetVertex(loop.Vertices[(i + 1) % n]);
            sum += a.Distance(b);
            count += 1;
        }
        return count == 0 ? 0.25 : sum / count;
    }

    /// <summary>
    /// Boundary-aware tooth ↔ observed-gingiva stitching.
    /// Primary transition: MeshStitchLoops / StitchVertexLoops_NearestV.
    /// Cap fill is fallback only for tiny residual openings.
    /// Bridge triangles are PRESENTATION_ONLY / DERIVED_GEOMETRY.
    /// </summary>
    private static WorkerResponse CervicalStitch(WorkerRequest request)
    {
        var verts = request.Vertices ?? throw new InvalidOperationException("vertices required");
        var faces = request.Faces ?? throw new InvalidOperationException("faces required for cervical_stitch");
        if (request.GingivaVertices == null || request.GingivaFaces == null || request.GingivaFaces.Count < 12)
        {
            return Fail("g3sharp_cervical_stitch", "Observed gingiva required for boundary-aware stitch.");
        }
        if (faces.Count < 4)
        {
            return Fail("g3sharp_cervical_stitch", "Too few tooth faces.");
        }

        string mode = (request.Params?.Mode ?? "stitch_nearest").Trim().ToLowerInvariant();
        double maxPairDist = request.Params?.MaxPairDistance ?? 2.5;
        double ambiguityRatio = request.Params?.AmbiguityRatio ?? 0.85;
        int minLoopVerts = Math.Max(request.Params?.MinLoopVertices ?? 8, 6);
        int bridgeGroup = 9001;

        var toothMesh = BuildIndexedMesh(verts, faces);
        MeshEditor.RemoveIsolatedTriangles(toothMesh);
        new MeshEditor(toothMesh).DisconnectAllBowties(8);
        var comps = new MeshConnectedComponents(toothMesh);
        comps.FindConnectedT();
        if (comps.Count > 1)
        {
            var largest = MeshConnectedComponents.LargestT(toothMesh);
            if (largest != null && largest.TriangleCount > 0) toothMesh = largest;
        }

        int beforeBoundary = CountBoundaryEdges(toothMesh);
        int toothVertCount = toothMesh.MaxVertexID; // after compact better
        toothMesh.CompactInPlace();
        toothVertCount = toothMesh.VertexCount;
        int toothTriCount = toothMesh.TriangleCount;

        // Prepare tooth cervical loop.
        var toothLoops = new MeshBoundaryLoops(toothMesh, true);
        toothLoops.Compute();
        if (toothLoops.Loops == null || toothLoops.Loops.Count == 0)
        {
            return Fail("g3sharp_cervical_stitch", "No tooth boundary loop.");
        }
        var toothLoop = toothLoops.Loops.OrderByDescending(l => l.VertexCount).First();
        if (toothLoop.VertexCount < minLoopVerts)
        {
            return Fail("g3sharp_cervical_stitch", "Tooth cervical loop too small.");
        }

        try
        {
            var smoother = new MeshLoopSmooth(toothMesh, toothLoop) { Alpha = 0.18, Rounds = 2 };
            if (smoother.Validate() == ValidationStatus.Ok) smoother.Smooth();
            toothLoop = EdgeLoop.FromVertices(toothMesh, toothLoop.Vertices, bAutoOrient: true) ?? toothLoop;
        }
        catch { }

        var gingivaMesh = BuildIndexedMesh(request.GingivaVertices, request.GingivaFaces);
        gingivaMesh.CompactInPlace();
        var gingivaLoops = new MeshBoundaryLoops(gingivaMesh, true);
        gingivaLoops.Compute();
        if (gingivaLoops.Loops == null || gingivaLoops.Loops.Count == 0)
        {
            return Fail("g3sharp_cervical_stitch", "No gingiva boundary loop.");
        }

        var pair = PairToothGingivaLoops(toothMesh, toothLoop, gingivaMesh, gingivaLoops.Loops, maxPairDist, ambiguityRatio, minLoopVerts);
        if (!pair.Ok)
        {
            return Fail("g3sharp_cervical_stitch", pair.Reason ?? "boundary pair rejected");
        }

        // Combine tooth + gingiva; stitch; then drop appended gingiva triangles (keep tooth + bridge).
        var combined = new DMesh3(toothMesh);
        var editor = new MeshEditor(combined);
        int[] mapV;
        if (!editor.AppendMesh(gingivaMesh, out mapV, -1))
        {
            return Fail("g3sharp_cervical_stitch", "Failed to append observed gingiva for stitch.");
        }
        int afterAppendTris = combined.TriangleCount;

        int[] gingivaLoopVerts = pair.GingivaLoop!.Vertices.Select(vid => mapV[vid]).ToArray();
        // Validate mapped loop.
        if (gingivaLoopVerts.Any(vid => vid < 0 || !combined.IsVertex(vid)))
        {
            return Fail("g3sharp_cervical_stitch", "Gingiva loop remap failed.");
        }

        EdgeLoop? gingivaLoopCombined = null;
        try
        {
            gingivaLoopCombined = EdgeLoop.FromVertices(combined, gingivaLoopVerts, bAutoOrient: true);
        }
        catch
        {
            gingivaLoopCombined = null;
        }
        if (gingivaLoopCombined == null)
        {
            return Fail("g3sharp_cervical_stitch", "Could not rebuild gingiva EdgeLoop on combined mesh.");
        }

        // Ensure tooth loop still valid on combined (vertex IDs unchanged for original tooth).
        EdgeLoop toothLoopCombined;
        try
        {
            toothLoopCombined = EdgeLoop.FromVertices(combined, toothLoop.Vertices, bAutoOrient: true) ?? toothLoop;
        }
        catch
        {
            toothLoopCombined = toothLoop;
        }

        int derivedTris = 0;
        string usedMode = mode;
        bool stitched = false;
        var stitchErrors = new List<string>();
        int trisBeforeStitch = combined.TriangleCount;
        var liveEditor = new MeshEditor(combined);

        var gingivaOrientations = new List<int[]> { (int[])gingivaLoopCombined.Vertices.Clone() };
        try
        {
            var reversed = (int[])gingivaLoopCombined.Vertices.Clone();
            Array.Reverse(reversed);
            gingivaOrientations.Add(reversed);
        }
        catch { }

        bool BuildAlignedLoops(int[] toothVerts, int[] gingivaVerts, int sampleCount, out int[] loopT, out int[] loopG)
        {
            loopT = Array.Empty<int>();
            loopG = Array.Empty<int>();
            int tN = toothVerts.Length;
            int gN = gingivaVerts.Length;
            if (tN < 6 || gN < 6) return false;
            int n = Math.Clamp(sampleCount, 12, Math.Min(96, Math.Min(tN, gN)));
            int bestOffset = 0;
            double bestCost = double.PositiveInfinity;
            for (int offset = 0; offset < gN; offset++)
            {
                double cost = 0;
                for (int i = 0; i < n; i++)
                {
                    int ti = toothVerts[(i * tN) / n];
                    int gi = gingivaVerts[(((i * gN) / n) + offset) % gN];
                    cost += combined.GetVertex(ti).Distance(combined.GetVertex(gi));
                }
                if (cost < bestCost)
                {
                    bestCost = cost;
                    bestOffset = offset;
                }
            }
            var tList = new List<int>(n);
            var gList = new List<int>(n);
            int lastT = -1, lastG = -1;
            for (int i = 0; i < n; i++)
            {
                int ti = toothVerts[(i * tN) / n];
                int gi = gingivaVerts[(((i * gN) / n) + bestOffset) % gN];
                if (ti == lastT || gi == lastG) continue;
                if (!combined.IsVertex(ti) || !combined.IsVertex(gi)) continue;
                tList.Add(ti);
                gList.Add(gi);
                lastT = ti;
                lastG = gi;
            }
            if (tList.Count < 8) return false;
            loopT = tList.ToArray();
            loopG = gList.ToArray();
            return true;
        }

        bool TryEqualStitchLoop(int[] toothVerts, int[] gingivaVerts, string tag)
        {
            try
            {
                if (!BuildAlignedLoops(toothVerts, gingivaVerts, 64, out var loopT, out var loopG))
                {
                    stitchErrors.Add($"{tag}: align_failed");
                    return false;
                }
                int[]? bridge = liveEditor.StitchLoop(loopT, loopG, bridgeGroup);
                bool ok = bridge != null && bridge.Length > 0;
                if (ok)
                {
                    derivedTris = bridge!.Length;
                    return true;
                }
                // Library strip fallback: explicit quad strip between aligned source loops.
                int added = 0;
                for (int i = 0; i < loopT.Length; i++)
                {
                    int t0 = loopT[i];
                    int t1 = loopT[(i + 1) % loopT.Length];
                    int g0 = loopG[i];
                    int g1 = loopG[(i + 1) % loopG.Length];
                    if (t0 == t1 || g0 == g1) continue;
                    int a = combined.AppendTriangle(t0, g0, t1, bridgeGroup);
                    int b = combined.AppendTriangle(t1, g0, g1, bridgeGroup);
                    if (a >= 0) added += 1;
                    if (b >= 0) added += 1;
                }
                if (added > 0)
                {
                    derivedTris = added;
                    return true;
                }
                stitchErrors.Add($"{tag}: StitchLoop empty and strip=0");
                return false;
            }
            catch (Exception ex)
            {
                stitchErrors.Add($"{tag}: {ex.GetType().Name}:{ex.Message}");
                return false;
            }
        }

        bool TryMeshStitchLoopsWithCorrespondences(EdgeLoop toothLoop, int[] gingivaVerts, string tag)
        {
            try
            {
                EdgeLoop? gLoop = EdgeLoop.FromVertices(combined, gingivaVerts, bAutoOrient: true);
                if (gLoop == null)
                {
                    stitchErrors.Add($"{tag}: gingiva EdgeLoop rebuild failed");
                    return false;
                }
                var stitcher = new MeshStitchLoops(combined, toothLoop, gLoop)
                {
                    TrustLoopOrientations = false,
                };
                // Establish correspondences — MeshStitchLoops does not support blind stitch.
                int step = Math.Max(1, toothLoop.VertexCount / 48);
                var c0 = new List<int>();
                var c1 = new List<int>();
                for (int i = 0; i < toothLoop.VertexCount; i += step)
                {
                    int vid = toothLoop.Vertices[i];
                    Vector3d p = combined.GetVertex(vid);
                    int nearestIdx = gLoop.FindNearestVertex(p);
                    if (nearestIdx < 0 || nearestIdx >= gLoop.Vertices.Length) continue;
                    c0.Add(vid);
                    c1.Add(gLoop.Vertices[nearestIdx]);
                }
                if (c0.Count < 3)
                {
                    stitchErrors.Add($"{tag}: insufficient correspondences");
                    return false;
                }
                stitcher.AddKnownCorrespondences(c0.ToArray(), c1.ToArray());
                bool ok = stitcher.Stitch();
                if (!ok) stitchErrors.Add($"{tag}: MeshStitchLoops.Stitch=false");
                else derivedTris = Math.Max(derivedTris, combined.TriangleCount - trisBeforeStitch);
                return ok;
            }
            catch (Exception ex)
            {
                stitchErrors.Add($"{tag}: {ex.GetType().Name}:{ex.Message}");
                return false;
            }
        }

        bool TryStitchNearest(int[] a, int[] b, string tag)
        {
            try
            {
                // Only boundary vertices — drop any non-boundary IDs that confuse the editor.
                var ba = a.Where(vid => combined.IsVertex(vid) && combined.IsBoundaryVertex(vid)).ToArray();
                var bb = b.Where(vid => combined.IsVertex(vid) && combined.IsBoundaryVertex(vid)).ToArray();
                if (ba.Length < 6 || bb.Length < 6)
                {
                    stitchErrors.Add($"{tag}: insufficient boundary verts ({ba.Length},{bb.Length})");
                    return false;
                }
                int[]? bridge = liveEditor.StitchVertexLoops_NearestV(ba, bb, bridgeGroup);
                bool ok = bridge != null && bridge.Length > 0;
                if (!ok) stitchErrors.Add($"{tag}: nearest_empty");
                else derivedTris = bridge!.Length;
                return ok;
            }
            catch (Exception ex)
            {
                stitchErrors.Add($"{tag}: {ex.GetType().Name}:{ex.Message}");
                return false;
            }
        }

        // Preferred order depends on requested mode, but equal-length StitchLoop is the robust primitive.
        if (mode == "stitch_loops" || mode == "constrained_remesh")
        {
            foreach (var gVerts in gingivaOrientations)
            {
                stitched = TryMeshStitchLoopsWithCorrespondences(toothLoopCombined, gVerts, "stitch_loops");
                if (stitched) { usedMode = "stitch_loops"; break; }
            }
            if (!stitched)
            {
                foreach (var gVerts in gingivaOrientations)
                {
                    stitched = TryEqualStitchLoop(toothLoopCombined.Vertices, gVerts, "stitch_loop_equal");
                    if (stitched) { usedMode = "stitch_loops"; break; }
                }
            }
        }

        if (!stitched && (mode == "stitch_nearest" || mode == "stitch_loops" || mode == "constrained_remesh"))
        {
            foreach (var gVerts in gingivaOrientations)
            {
                stitched = TryEqualStitchLoop(toothLoopCombined.Vertices, gVerts, "stitch_nearest_equal");
                if (stitched)
                {
                    usedMode = mode == "constrained_remesh" ? "constrained_remesh" : "stitch_nearest";
                    break;
                }
            }
            if (!stitched)
            {
                foreach (var gVerts in gingivaOrientations)
                {
                    stitched = TryStitchNearest(toothLoopCombined.Vertices, gVerts, "stitch_nearest");
                    if (stitched)
                    {
                        usedMode = mode == "constrained_remesh" ? "constrained_remesh" : "stitch_nearest";
                        break;
                    }
                }
            }
        }

        if (!stitched)
        {
            string detail = string.Join(" | ", stitchErrors.Take(6));
            return Fail(
                "g3sharp_cervical_stitch",
                $"Stitch failed for mode={mode}; pairDist={pair.MeanDistance:F3}; {detail}");
        }

        // Remove appended gingiva surface triangles (keep tooth + new bridge).
        var remove = new List<int>();
        foreach (int tid in combined.TriangleIndices())
        {
            if (tid >= toothTriCount && tid < afterAppendTris)
            {
                remove.Add(tid);
            }
        }
        if (remove.Count > 0)
        {
            MeshEditor.RemoveTriangles(combined, remove, bRemoveIsolatedVerts: false);
        }

        // Count bridge triangles = those using at least one gingiva-origin vertex.
        if (derivedTris == 0)
        {
            foreach (int tid in combined.TriangleIndices())
            {
                if (tid < toothTriCount) continue;
                Index3i t = combined.GetTriangle(tid);
                if (t.a >= toothVertCount || t.b >= toothVertCount || t.c >= toothVertCount)
                {
                    derivedTris += 1;
                }
            }
        }

        if (mode == "constrained_remesh" || usedMode == "constrained_remesh")
        {
            try
            {
                var bridgeTris = new List<int>();
                foreach (int tid in combined.TriangleIndices())
                {
                    Index3i t = combined.GetTriangle(tid);
                    if (t.a >= toothVertCount || t.b >= toothVertCount || t.c >= toothVertCount)
                    {
                        bridgeTris.Add(tid);
                    }
                }
                if (bridgeTris.Count > 0)
                {
                    var region = ExpandTriangleOneRing(combined, bridgeTris.ToHashSet());
                    var gingivaTarget = MeshProjectionTarget.Auto(gingivaMesh);
                    double targetLen = EstimateTargetEdgeLength(combined, region);
                    var remesh = new RegionRemesher(combined, region.Where(combined.IsTriangle).ToArray())
                    {
                        SmoothSpeedT = 0.25,
                        EnableFlips = true,
                        EnableCollapses = true,
                        EnableSplits = true,
                        PreventNormalFlips = true,
                    };
                    remesh.SetProjectionTarget(gingivaTarget);
                    remesh.SetTargetEdgeLength(Math.Clamp(targetLen, 0.1, 0.4));
                    for (int k = 0; k < 4; k++) remesh.BasicRemeshPass();
                    remesh.BackPropropagate();
                    usedMode = "constrained_remesh";
                }
            }
            catch
            {
                // Keep stitch without remesh polish.
            }
        }

        // Tiny residual micro-cap only if still open and small.
        int afterBoundary = CountBoundaryEdges(combined);
        int residualFilled = 0;
        if (afterBoundary > 0 && afterBoundary <= 24)
        {
            try
            {
                var loops = new MeshBoundaryLoops(combined, true);
                loops.Compute();
                foreach (var loop in loops.Loops.OrderBy(l => l.VertexCount).Take(2))
                {
                    if (loop.VertexCount < 4 || loop.VertexCount > 16) continue;
                    var minimal = new MinimalHoleFill(combined, loop)
                    {
                        OptimizeDevelopability = true,
                        OptimizeTriangles = true,
                    };
                    if (minimal.Apply() && minimal.FillTriangles != null)
                    {
                        residualFilled += minimal.FillTriangles.Length;
                        derivedTris += minimal.FillTriangles.Length;
                    }
                }
            }
            catch { }
            afterBoundary = CountBoundaryEdges(combined);
        }

        combined.CompactInPlace();
        // Keep dominant component (tooth + bridge).
        var outComps = new MeshConnectedComponents(combined);
        outComps.FindConnectedT();
        if (outComps.Count > 1)
        {
            var largest = MeshConnectedComponents.LargestT(combined);
            if (largest != null && largest.TriangleCount > 0) combined = largest;
            combined.CompactInPlace();
        }

        var response = MeshResponse("g3sharp_cervical_stitch", combined, pair.GingivaLoopIndex);
        response.DerivedTriangleCount = derivedTris + residualFilled;
        response.BoundaryEdgesBefore = beforeBoundary;
        response.BoundaryEdgesAfter = CountBoundaryEdges(combined);
        response.LoopsClosed = residualFilled > 0 ? 1 : 0;
        response.GeometryClassification = "PRESENTATION_ONLY_DERIVED_GEOMETRY";
        response.AlgorithmVersion = WorkerVersion.Version;
        response.StitchMode = usedMode;
        response.PairDistance = pair.MeanDistance;
        response.PairAmbiguity = pair.Ambiguity;
        response.ToothLoopVertexCount = toothLoop.VertexCount;
        response.GingivaLoopVertexCount = pair.GingivaLoop!.VertexCount;
        response.GingivaLoopIndex = pair.GingivaLoopIndex;
        response.ResidualMicroCapTriangles = residualFilled;
        return response;
    }

    private sealed class LoopPairResult
    {
        public bool Ok { get; set; }
        public string? Reason { get; set; }
        public EdgeLoop? GingivaLoop { get; set; }
        public int GingivaLoopIndex { get; set; } = -1;
        public double MeanDistance { get; set; } = double.PositiveInfinity;
        public double Ambiguity { get; set; } = 1.0;
    }

    private static LoopPairResult PairToothGingivaLoops(
        DMesh3 toothMesh,
        EdgeLoop toothLoop,
        DMesh3 gingivaMesh,
        List<EdgeLoop> gingivaLoops,
        double maxPairDist,
        double ambiguityRatio,
        int minLoopVerts)
    {
        Vector3d toothCentroid = LoopCentroid(toothMesh, toothLoop);
        Vector3d toothNormal = LoopNormal(toothMesh, toothLoop, toothCentroid);
        var scored = new List<(int index, EdgeLoop loop, double meanDist, double centroidDist, double orient)>();

        for (int i = 0; i < gingivaLoops.Count; i++)
        {
            var loop = gingivaLoops[i];
            if (loop.VertexCount < minLoopVerts) continue;
            // Reject tiny noise loops and huge outer-scan loops that dwarf the tooth.
            if (loop.VertexCount > toothLoop.VertexCount * 8) continue;
            Vector3d gCentroid = LoopCentroid(gingivaMesh, loop);
            double centroidDist = toothCentroid.Distance(gCentroid);
            if (centroidDist > maxPairDist * 3.0) continue;
            double meanDist = MeanNearestLoopDistance(toothMesh, toothLoop, gingivaMesh, loop);
            if (meanDist > maxPairDist) continue;
            Vector3d gNormal = LoopNormal(gingivaMesh, loop, gCentroid);
            double orient = Math.Abs(toothNormal.Dot(gNormal)); // 0..1, prefer aligned or anti-aligned planes
            // Prefer facing/compatible planes; reject near-orthogonal wild loops.
            if (orient < 0.15) continue;
            scored.Add((i, loop, meanDist, centroidDist, orient));
        }

        if (scored.Count == 0)
        {
            return new LoopPairResult { Ok = false, Reason = "no gingiva loop within pairing thresholds" };
        }

        scored = scored
            .OrderBy(s => s.meanDist)
            .ThenBy(s => s.centroidDist)
            .ThenByDescending(s => s.orient)
            .ToList();
        var best = scored[0];
        double ambiguity = 1.0;
        if (scored.Count > 1 && best.meanDist > 1e-6)
        {
            ambiguity = scored[1].meanDist / best.meanDist;
            // Ambiguous when the runner-up is nearly as close as the best pair.
            double minSeparation = 1.0 / Math.Max(ambiguityRatio, 0.05);
            if (ambiguity < minSeparation)
            {
                return new LoopPairResult
                {
                    Ok = false,
                    Reason = $"ambiguous gingiva loop pairing (best={best.meanDist:F3}, second={scored[1].meanDist:F3})",
                    MeanDistance = best.meanDist,
                    Ambiguity = ambiguity,
                };
            }
        }

        return new LoopPairResult
        {
            Ok = true,
            GingivaLoop = best.loop,
            GingivaLoopIndex = best.index,
            MeanDistance = best.meanDist,
            Ambiguity = ambiguity,
        };
    }

    private static Vector3d LoopCentroid(DMesh3 mesh, EdgeLoop loop)
    {
        Vector3d sum = Vector3d.Zero;
        int n = 0;
        foreach (int vid in loop.Vertices)
        {
            sum += mesh.GetVertex(vid);
            n += 1;
        }
        return n == 0 ? Vector3d.Zero : sum / n;
    }

    private static Vector3d LoopNormal(DMesh3 mesh, EdgeLoop loop, Vector3d centroid)
    {
        Vector3d n = Vector3d.Zero;
        int count = loop.Vertices.Length;
        for (int i = 0; i < count; i++)
        {
            Vector3d a = mesh.GetVertex(loop.Vertices[i]) - centroid;
            Vector3d b = mesh.GetVertex(loop.Vertices[(i + 1) % count]) - centroid;
            n += a.Cross(b);
        }
        if (n.Length < 1e-12) return Vector3d.AxisY;
        n.Normalize();
        return n;
    }

    private static double MeanNearestLoopDistance(DMesh3 meshA, EdgeLoop loopA, DMesh3 meshB, EdgeLoop loopB)
    {
        double sum = 0;
        int n = 0;
        foreach (int vid in loopA.Vertices)
        {
            Vector3d p = meshA.GetVertex(vid);
            double best = double.PositiveInfinity;
            foreach (int uid in loopB.Vertices)
            {
                double d = p.Distance(meshB.GetVertex(uid));
                if (d < best) best = d;
            }
            if (double.IsFinite(best))
            {
                sum += best;
                n += 1;
            }
        }
        return n == 0 ? double.PositiveInfinity : sum / n;
    }

    private static HashSet<int> ExpandTriangleOneRing(DMesh3 mesh, HashSet<int> seed)
    {
        var expanded = new HashSet<int>(seed);
        foreach (int tid in seed)
        {
            if (!mesh.IsTriangle(tid)) continue;
            Index3i tri = mesh.GetTriangle(tid);
            for (int i = 0; i < 3; i++)
            {
                int vid = tri[i];
                foreach (int nbr in mesh.VtxTrianglesItr(vid))
                {
                    expanded.Add(nbr);
                }
            }
        }
        return expanded;
    }

    private static double EstimateTargetEdgeLength(DMesh3 mesh, HashSet<int> tris)
    {
        double sum = 0;
        int count = 0;
        foreach (int tid in tris)
        {
            if (!mesh.IsTriangle(tid)) continue;
            Index3i t = mesh.GetTriangle(tid);
            for (int i = 0; i < 3; i++)
            {
                Vector3d a = mesh.GetVertex(t[i]);
                Vector3d b = mesh.GetVertex(t[(i + 1) % 3]);
                sum += a.Distance(b);
                count += 1;
                if (count >= 120) break;
            }
            if (count >= 120) break;
        }
        return count == 0 ? 0.25 : sum / count;
    }

    private static int CountBoundaryEdges(DMesh3 mesh)
    {
        int count = 0;
        foreach (int eid in mesh.BoundaryEdgeIndices())
        {
            count += 1;
        }
        return count;
    }

    /// <summary>
    /// PRESENTATION_ONLY horseshoe base via MeshBoundaryLoops + MeshLoopSmooth +
    /// MeshExtrudeLoop + planar TriangulatedPolygonGenerator bottom.
    /// Does not mutate the caller's observed gingiva (works on a copy) and does not
    /// invent palate/floor anatomy beyond a flat presentation plate under the loop.
    /// </summary>
    private static WorkerResponse HorseshoeBase(WorkerRequest request)
    {
        var verts = request.Vertices ?? throw new InvalidOperationException("vertices required");
        var faces = request.Faces ?? throw new InvalidOperationException("faces required for horseshoe_base");
        if (faces.Count < 8)
        {
            return Fail("g3sharp_horseshoe_base", "Too few faces for horseshoe base.");
        }

        double height = Math.Clamp(request.Params?.BaseHeight ?? 8.0, 1.0, 40.0);
        int smoothRounds = Math.Clamp(request.Params?.SmoothIterations ?? 6, 0, 24);
        string arch = (request.Params?.Arch ?? "upper").Trim().ToLowerInvariant();
        string upAxis = (request.Params?.UpAxis ?? "auto").Trim().ToLowerInvariant();

        var source = BuildIndexedMesh(verts, faces);
        var work = new DMesh3(source);
        int beforeBoundary = CountBoundaryEdges(work);
        if (upAxis is "auto" or "")
        {
            upAxis = InferUpAxis(work);
        }

        MeshBoundaryLoops loops;
        try
        {
            loops = new MeshBoundaryLoops(work, true);
        }
        catch (Exception ex)
        {
            return Fail("g3sharp_horseshoe_base", $"MeshBoundaryLoops failed: {ex.Message}");
        }
        if (loops.Count == 0)
        {
            return Fail("g3sharp_horseshoe_base", "No boundary loop for horseshoe extrusion.");
        }

        EdgeLoop loop = loops.Loops.OrderByDescending(l => l.VertexCount).First();
        if (loop.VertexCount < 12)
        {
            return Fail("g3sharp_horseshoe_base", "Boundary loop too short for horseshoe base.");
        }

        try
        {
            var smoother = new MeshLoopSmooth(work, loop)
            {
                Alpha = 0.28,
                Rounds = smoothRounds,
            };
            if (smoother.Validate() == ValidationStatus.Ok)
            {
                smoother.Smooth();
            }
            loop = EdgeLoop.FromVertices(work, loop.Vertices, bAutoOrient: true) ?? loop;
        }
        catch
        {
            // Smoothing is best-effort.
        }

        Vector3d meshCentroid = Vector3d.Zero;
        int vCount = 0;
        foreach (int vid in work.VertexIndices())
        {
            meshCentroid += work.GetVertex(vid);
            vCount += 1;
        }
        if (vCount > 0) meshCentroid /= vCount;
        Vector3d loopCentroid = LoopCentroid(work, loop);
        Vector3d up = upAxis switch
        {
            "x" => Vector3d.AxisX,
            "y" => Vector3d.AxisY,
            _ => Vector3d.AxisZ,
        };
        // Extrude away from crowns so the model sits on a flat plate.
        Vector3d down = ((meshCentroid - loopCentroid).Dot(up) >= 0.0) ? -up : up;
        down = down.Normalized * height;

        var extrude = new MeshExtrudeLoop(work, loop)
        {
            PositionF = (pos, n, vid) => pos + down,
        };
        if (extrude.Validate() != ValidationStatus.Ok || !extrude.Extrude(1))
        {
            return Fail("g3sharp_horseshoe_base", "MeshExtrudeLoop failed.");
        }
        if (extrude.NewLoop == null || extrude.NewTriangles == null || extrude.NewTriangles.Length == 0)
        {
            return Fail("g3sharp_horseshoe_base", "MeshExtrudeLoop produced no wall triangles.");
        }

        // Extract wall triangles into a dedicated base mesh (observed gingiva discarded).
        var baseMesh = new DMesh3();
        var vidMap = new Dictionary<int, int>();
        int MapVid(int src)
        {
            if (vidMap.TryGetValue(src, out int mapped)) return mapped;
            int nid = baseMesh.AppendVertex(work.GetVertex(src));
            vidMap[src] = nid;
            return nid;
        }
        foreach (int tid in extrude.NewTriangles)
        {
            if (!work.IsTriangle(tid)) continue;
            Index3i t = work.GetTriangle(tid);
            baseMesh.AppendTriangle(MapVid(t.a), MapVid(t.b), MapVid(t.c));
        }

        // Planar bottom via TriangulatedPolygonGenerator (not MeshLoopClosure / generic hole fill).
        // Weld plate boundary vertices onto the extruded NewLoop so wall+plate form one component.
        EdgeLoop bottom = extrude.NewLoop;
        Vector3d planeOrigin = LoopCentroid(work, bottom);
        Vector3d planeNormal = LoopNormal(work, bottom, planeOrigin);
        if (planeNormal.LengthSquared < 1e-12)
        {
            planeNormal = up;
        }
        planeNormal = planeNormal.Normalized;
        // Ensure plate faces away from crowns (same side as extrusion).
        if (planeNormal.Dot(down) < 0)
        {
            planeNormal = -planeNormal;
        }
        var frame = new Frame3f((Vector3f)planeOrigin, (Vector3f)planeNormal);

        var bottomWorkVids = bottom.Vertices.ToList();
        foreach (int vid in bottomWorkVids)
        {
            MapVid(vid);
        }

        var polyPts = new List<Vector2d>(bottomWorkVids.Count);
        foreach (int vid in bottomWorkVids)
        {
            Vector2f uv = frame.ToPlaneUV((Vector3f)work.GetVertex(vid), 2);
            polyPts.Add(new Vector2d(uv.x, uv.y));
        }
        // Drop near-duplicate consecutive UV samples (smoothed dental loops often collinear-cluster).
        {
            double cleanEps = Math.Max(1e-5, Math.Sqrt(Math.Abs(new Polygon2d(polyPts).Bounds.Area)) * 1e-5);
            double cleanEps2 = cleanEps * cleanEps;
            var cleanedPts = new List<Vector2d>(polyPts.Count);
            var cleanedVids = new List<int>(bottomWorkVids.Count);
            for (int i = 0; i < polyPts.Count; i++)
            {
                if (cleanedPts.Count > 0 && polyPts[i].DistanceSquared(cleanedPts[^1]) <= cleanEps2)
                {
                    continue;
                }
                cleanedPts.Add(polyPts[i]);
                cleanedVids.Add(bottomWorkVids[i]);
            }
            if (cleanedPts.Count >= 3
                && cleanedPts[0].DistanceSquared(cleanedPts[^1]) <= cleanEps2)
            {
                cleanedPts.RemoveAt(cleanedPts.Count - 1);
                cleanedVids.RemoveAt(cleanedVids.Count - 1);
            }
            polyPts = cleanedPts;
            bottomWorkVids = cleanedVids;
        }

        var polygon = new Polygon2d(polyPts);
        if (polygon.IsClockwise)
        {
            polygon.Reverse();
            bottomWorkVids.Reverse();
        }
        if (polygon.VertexCount < 3 || Math.Abs(polygon.Area) < 1e-6)
        {
            return Fail("g3sharp_horseshoe_base", "Projected base polygon is degenerate.");
        }

        // Ear-clip the projected simple polygon onto the extruded bottom loop vids.
        // TriangulatedPolygonGenerator fails closed on dense dental boundaries (~1.5k verts).
        EarClipResult clip;
        try
        {
            clip = EarClipTriangulate(polygon);
        }
        catch (Exception ex)
        {
            return Fail("g3sharp_horseshoe_base", $"Planar base triangulation failed: {ex.Message}");
        }

        int plateAdded = 0;
        int plateRejected = 0;
        bool TryAdd(int a, int b, int c)
        {
            if (a == b || b == c || a == c)
            {
                plateRejected += 1;
                return false;
            }
            int added = baseMesh.AppendTriangle(a, b, c);
            if (added == DMesh3.InvalidID)
            {
                added = baseMesh.AppendTriangle(a, c, b);
            }
            if (added == DMesh3.InvalidID)
            {
                plateRejected += 1;
                return false;
            }
            plateAdded += 1;
            return true;
        }

        foreach (Index3i t in clip.Triangles)
        {
            TryAdd(MapVid(bottomWorkVids[t.a]), MapVid(bottomWorkVids[t.b]), MapVid(bottomWorkVids[t.c]));
        }

        // Small leftover pocket only: insert one planar centroid vertex.
        // Reject large remainders so we never recreate a whole-base centroid fan.
        if (clip.Remainder.Count >= 3)
        {
            if (clip.Remainder.Count > Math.Max(64, bottomWorkVids.Count / 5))
            {
                return Fail(
                    "g3sharp_horseshoe_base",
                    $"Planar plate ear-clip remainder too large ({clip.Remainder.Count}/{bottomWorkVids.Count})."
                );
            }
            Vector3d center = Vector3d.Zero;
            foreach (int ri in clip.Remainder)
            {
                center += work.GetVertex(bottomWorkVids[ri]);
            }
            center /= clip.Remainder.Count;
            int centerVid = baseMesh.AppendVertex(center);
            for (int k = 0; k < clip.Remainder.Count; k++)
            {
                int ra = MapVid(bottomWorkVids[clip.Remainder[k]]);
                int rb = MapVid(bottomWorkVids[clip.Remainder[(k + 1) % clip.Remainder.Count]]);
                TryAdd(centerVid, ra, rb);
            }
        }

        if (plateAdded < Math.Max(1, bottomWorkVids.Count / 8))
        {
            return Fail(
                "g3sharp_horseshoe_base",
                $"Planar plate stitch produced too few triangles (added={plateAdded}, rejected={plateRejected})."
            );
        }

        baseMesh.CompactInPlace();
        if (baseMesh.TriangleCount < 8)
        {
            return Fail("g3sharp_horseshoe_base", "Horseshoe base produced too few triangles.");
        }

        var components = new MeshConnectedComponents(baseMesh);
        components.FindConnectedT();
        if (components.Count != 1)
        {
            return Fail(
                "g3sharp_horseshoe_base",
                $"Wall/plate stitch failed: expected 1 component, got {components.Count}."
            );
        }

        int boundaryAfter = CountBoundaryEdges(baseMesh);
        // Open top rim is expected (presentation shell under gingiva); reject unstitched bottoms.
        if (boundaryAfter > bottom.VertexCount * 3)
        {
            return Fail(
                "g3sharp_horseshoe_base",
                $"Excessive boundary after stitch ({boundaryAfter} edges)."
            );
        }

        var response = MeshResponse("g3sharp_horseshoe_base", baseMesh, (int)Math.Round(height * 10));
        response.BoundaryEdgesBefore = beforeBoundary;
        response.BoundaryEdgesAfter = boundaryAfter;
        response.DerivedTriangleCount = baseMesh.TriangleCount;
        response.GeometryClassification = "PRESENTATION_ONLY";
        response.StitchMode = $"MeshExtrudeLoop+EarClipPlate+loopWeld;arch={arch};up={upAxis}";
        response.SourceGeometryUnchanged = true;
        response.ClinicalSegmentationUnchanged = true;
        response.PresentationOnly = true;
        return response;
    }

    private static string InferUpAxis(DMesh3 mesh)
    {
        AxisAlignedBox3d bounds = mesh.CachedBounds;
        Vector3d ext = bounds.Max - bounds.Min;
        if (ext.y <= ext.x && ext.y <= ext.z) return "y";
        if (ext.z <= ext.x && ext.z <= ext.y) return "z";
        return "x";
    }

    private sealed class EarClipResult
    {
        public List<Index3i> Triangles { get; init; } = new();
        public List<int> Remainder { get; init; } = new();
    }

    /// <summary>Simple-polygon ear clipping in 2D. Polygon must be CCW and non-self-intersecting.</summary>
    private static EarClipResult EarClipTriangulate(Polygon2d polygon)
    {
        int n = polygon.VertexCount;
        if (n < 3) throw new InvalidOperationException("polygon needs >= 3 vertices");
        var idx = new List<int>(n);
        for (int i = 0; i < n; i++) idx.Add(i);
        var tris = new List<Index3i>(Math.Max(1, n - 2));
        int guard = 0;
        int maxGuard = n * n + 16;
        while (idx.Count > 3 && guard++ < maxGuard)
        {
            bool clipped = false;
            for (int i = 0; i < idx.Count; i++)
            {
                int i0 = idx[(i - 1 + idx.Count) % idx.Count];
                int i1 = idx[i];
                int i2 = idx[(i + 1) % idx.Count];
                Vector2d a = polygon[i0];
                Vector2d b = polygon[i1];
                Vector2d c = polygon[i2];
                // Ear tip must be a convex vertex (positive cross for CCW).
                Vector2d ab = b - a;
                Vector2d bc = c - b;
                if (ab.x * bc.y - ab.y * bc.x <= 1e-12) continue;
                bool contains = false;
                for (int j = 0; j < idx.Count; j++)
                {
                    int pj = idx[j];
                    if (pj == i0 || pj == i1 || pj == i2) continue;
                    if (PointInTriangle(polygon[pj], a, b, c))
                    {
                        contains = true;
                        break;
                    }
                }
                if (contains) continue;
                tris.Add(new Index3i(i0, i1, i2));
                idx.RemoveAt(i);
                clipped = true;
                break;
            }
            if (!clipped) break;
        }
        if (idx.Count == 3)
        {
            tris.Add(new Index3i(idx[0], idx[1], idx[2]));
            idx.Clear();
        }
        if (tris.Count < Math.Max(1, n / 8) && idx.Count < 3)
        {
            throw new InvalidOperationException(
                $"ear-clip incomplete: got {tris.Count} tris for {n} verts"
            );
        }
        return new EarClipResult { Triangles = tris, Remainder = idx };
    }

    private static bool PointInTriangle(Vector2d p, Vector2d a, Vector2d b, Vector2d c)
    {
        // Barycentric with slight negative tolerance so boundary points of other ears don't block.
        double d1 = Sign(p, a, b);
        double d2 = Sign(p, b, c);
        double d3 = Sign(p, c, a);
        bool hasNeg = (d1 < -1e-12) || (d2 < -1e-12) || (d3 < -1e-12);
        bool hasPos = (d1 > 1e-12) || (d2 > 1e-12) || (d3 > 1e-12);
        return !(hasNeg && hasPos);
    }

    private static double Sign(Vector2d p1, Vector2d p2, Vector2d p3)
    {
        return (p1.x - p3.x) * (p2.y - p3.y) - (p2.x - p3.x) * (p1.y - p3.y);
    }

    private static DMesh3 PostProcess(DMesh3 mesh, WorkerParams? parameters)
    {
        if (mesh == null || mesh.TriangleCount == 0)
        {
            return new DMesh3();
        }

        // Keep the dominant connected component; drop tiny shards (presentation cleanup).
        var components = new MeshConnectedComponents(mesh);
        components.FindConnectedT();
        if (components.Count > 1)
        {
            // For single-tooth reconstruction, keep only the largest component.
            var largest = MeshConnectedComponents.LargestT(mesh);
            if (largest != null && largest.TriangleCount > 0)
            {
                mesh = largest;
            }
        }
        MeshEditor.RemoveIsolatedTriangles(mesh);

        int rounds = parameters?.SmoothIterations ?? 0;
        if (rounds > 0)
        {
            var vids = mesh.VertexIndices().ToArray();
            var smoother = new MeshIterativeSmooth(mesh, vids, false)
            {
                Alpha = 0.12,
                Rounds = rounds,
                SmoothType = MeshIterativeSmooth.SmoothTypes.Uniform,
            };
            smoother.Smooth();
        }

        if (parameters?.RemeshTargetEdgeLength is > 0)
        {
            var remesh = new Remesher(mesh)
            {
                SmoothSpeedT = 0.2,
                EnableFlips = true,
                EnableCollapses = true,
                EnableSplits = true,
            };
            remesh.SetTargetEdgeLength(parameters.RemeshTargetEdgeLength.Value);
            remesh.BasicRemeshPass();
        }

        mesh.CompactInPlace();
        return mesh;
    }

    private static DMesh3 BuildPointMesh(List<double[]> verts, List<double[]>? normals)
    {
        var vertices = new Vector3d[verts.Count];
        var norms = new Vector3f[verts.Count];
        for (int i = 0; i < verts.Count; i++)
        {
            vertices[i] = new Vector3d(verts[i][0], verts[i][1], verts[i][2]);
            if (normals != null && i < normals.Count)
            {
                norms[i] = new Vector3f((float)normals[i][0], (float)normals[i][1], (float)normals[i][2]);
            }
            else
            {
                norms[i] = Vector3f.AxisY;
            }
        }
        // Degenerate tris are required by DMesh3Builder point-set path used by PointAABBTree3.
        var tris = new int[verts.Count * 3];
        for (int i = 0; i < verts.Count; i++)
        {
            tris[i * 3] = i;
            tris[i * 3 + 1] = i;
            tris[i * 3 + 2] = i;
        }
        return DMesh3Builder.Build(vertices, tris, norms);
    }

    private static DMesh3 BuildIndexedMesh(List<double[]> verts, List<int[]> faces)
    {
        var vertices = new Vector3d[verts.Count];
        for (int i = 0; i < verts.Count; i++)
        {
            vertices[i] = new Vector3d(verts[i][0], verts[i][1], verts[i][2]);
        }
        var tris = new int[faces.Count * 3];
        for (int i = 0; i < faces.Count; i++)
        {
            tris[i * 3] = faces[i][0];
            tris[i * 3 + 1] = faces[i][1];
            tris[i * 3 + 2] = faces[i][2];
        }
        var normals = Enumerable.Repeat(Vector3f.AxisY, vertices.Length);
        var mesh = DMesh3Builder.Build<Vector3d, int, Vector3f>(vertices, tris, normals);
        return mesh;
    }

    private static WorkerResponse MeshResponse(string algorithm, DMesh3 mesh, int resolutionHint)
    {
        if (mesh.TriangleCount == 0 || mesh.VertexCount == 0)
        {
            return Fail(algorithm, "Reconstruction produced an empty mesh.");
        }

        var vertices = new List<double[]>(mesh.VertexCount);
        var map = new Dictionary<int, int>();
        foreach (int vid in mesh.VertexIndices())
        {
            map[vid] = vertices.Count;
            var v = mesh.GetVertex(vid);
            vertices.Add(new[] { v.x, v.y, v.z });
        }
        var faces = new List<int[]>(mesh.TriangleCount);
        foreach (int tid in mesh.TriangleIndices())
        {
            Index3i t = mesh.GetTriangle(tid);
            faces.Add(new[] { map[t.a], map[t.b], map[t.c] });
        }

        return new WorkerResponse
        {
            Ok = true,
            Algorithm = algorithm,
            AlgorithmVersion = WorkerVersion.Version,
            Vertices = vertices,
            Faces = faces,
            TriangleCount = faces.Count,
            VertexCount = vertices.Count,
            ResolutionHint = resolutionHint,
            PresentationOnly = true,
            ClinicalSegmentationUnchanged = true,
            SourceGeometryUnchanged = true,
        };
    }

    private static WorkerResponse Fail(string algorithm, string error) => new()
    {
        Ok = false,
        Algorithm = algorithm,
        AlgorithmVersion = WorkerVersion.Version,
        Error = error,
        PresentationOnly = true,
        ClinicalSegmentationUnchanged = true,
        SourceGeometryUnchanged = true,
    };
}

internal static class WorkerVersion
{
    public const string Version = "ux2r-g3sharp-1.3.3-horseshoe";
}

internal sealed class PwnImplicit : BoundedImplicitFunction3d
{
    public required PointAABBTree3 Spatial { get; init; }

    public AxisAlignedBox3d Bounds() => Spatial.Bounds;

    public double Value(ref Vector3d pt) => -(Spatial.FastWindingNumber(pt) - 0.5);
}

internal sealed class WorkerRequest
{
    public string Op { get; set; } = "";
    public List<double[]>? Vertices { get; set; }
    public List<int[]>? Faces { get; set; }
    public List<double[]>? Normals { get; set; }
    public List<double[]>? GingivaVertices { get; set; }
    public List<int[]>? GingivaFaces { get; set; }
    public WorkerParams? Params { get; set; }
}

internal sealed class WorkerParams
{
    public int? CubeDiv { get; set; }
    public int? SdfCells { get; set; }
    public int? MinComponentTriangles { get; set; }
    public int? SmoothIterations { get; set; }
    public double? RemeshTargetEdgeLength { get; set; }
    public int? RemeshPasses { get; set; }
    public double? SourceProjectionBlend { get; set; }
    public int? MinLoopVertices { get; set; }
    public int? MaxLoops { get; set; }
    public string? Mode { get; set; }
    public double? MaxPairDistance { get; set; }
    public double? AmbiguityRatio { get; set; }
    public double? BaseHeight { get; set; }
    public string? Arch { get; set; }
    public string? UpAxis { get; set; }
}

internal sealed class WorkerResponse
{
    public bool Ok { get; set; }
    public string? Error { get; set; }
    public string? Algorithm { get; set; }
    public string? AlgorithmVersion { get; set; }
    public List<double[]>? Vertices { get; set; }
    public List<int[]>? Faces { get; set; }
    public int TriangleCount { get; set; }
    public int VertexCount { get; set; }
    public int ResolutionHint { get; set; }
    public double RuntimeMs { get; set; }
    public double PeakRssMb { get; set; }
    public long GcBytesDelta { get; set; }
    public bool PresentationOnly { get; set; }
    public bool ClinicalSegmentationUnchanged { get; set; }
    public bool SourceGeometryUnchanged { get; set; }
    public int DerivedTriangleCount { get; set; }
    public int BoundaryEdgesBefore { get; set; }
    public int BoundaryEdgesAfter { get; set; }
    public int LoopsClosed { get; set; }
    public string? GeometryClassification { get; set; }
    public string? StitchMode { get; set; }
    public double PairDistance { get; set; }
    public double PairAmbiguity { get; set; }
    public int ToothLoopVertexCount { get; set; }
    public int GingivaLoopVertexCount { get; set; }
    public int GingivaLoopIndex { get; set; }
    public int ResidualMicroCapTriangles { get; set; }
}
