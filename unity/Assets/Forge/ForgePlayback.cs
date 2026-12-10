using System;
using UnityEngine;
using UnityEngine.Rendering;

namespace Forge
{
    [Serializable]
    public sealed class CacheFrame
    {
        public float seconds;
        public float[] positions;
    }

    [Serializable]
    public sealed class MeshCache
    {
        public string schema, coordinates;
        public float metersPerUnit, frameZeroWidthMeters;
        public int vertexCount, frameCount, referenceVertex;
        public float[] referencePosition;
        public int[] triangleIndices;
        public CacheFrame[] frames;

        public static MeshCache Parse(TextAsset asset)
        {
            if (!asset) throw new ArgumentException("Choose a .forge.json clip.");
            var cache = JsonUtility.FromJson<MeshCache>(asset.text);
            if (cache == null) throw new FormatException("Missing cache data.");
            cache.Validate();
            return cache;
        }

        public static Vector3 Convert(float[] values, int offset)
        {
            return new Vector3(values[offset], values[offset + 1], -values[offset + 2]);
        }

        private static bool Finite(float value) => !float.IsInfinity(value) && !float.IsNaN(value);

        public int[] UnityTriangles()
        {
            var indices = (int[])triangleIndices.Clone();
            for (int i = 0; i < indices.Length; i += 3)
            {
                int second = indices[i + 1];
                indices[i + 1] = indices[i + 2];
                indices[i + 2] = second;
            }
            return indices;
        }

        private void Validate()
        {
            if (schema != "forge-cache-v1" || metersPerUnit != 1f ||
                coordinates != "right-handed; x-right; y-up; z-toward-viewer")
                throw new FormatException("Unsupported cache schema or coordinate convention.");
            if (vertexCount < 3 || vertexCount > 1000000 || frameCount < 1 || frames == null ||
                frames.Length != frameCount || triangleIndices == null || triangleIndices.Length < 3 ||
                triangleIndices.Length % 3 != 0)
                throw new FormatException("Invalid topology or frame count.");
            foreach (int index in triangleIndices)
                if (index < 0 || index >= vertexCount) throw new FormatException("Triangle index out of range.");

            float previous = -1f;
            foreach (var frame in frames)
            {
                if (frame == null || !Finite(frame.seconds) || frame.seconds <= previous ||
                    frame.positions == null || frame.positions.Length != 3 * vertexCount)
                    throw new FormatException("Invalid timestamp or vertex array.");
                foreach (float value in frame.positions)
                    if (!Finite(value)) throw new FormatException("Non-finite vertex.");
                previous = frame.seconds;
            }
            if (frames[0].seconds != 0f || referencePosition == null || referencePosition.Length != 3 ||
                referenceVertex < 0 || referenceVertex >= vertexCount || !Finite(frameZeroWidthMeters))
                throw new FormatException("Missing orientation or scale reference.");
            Vector3 mark = Convert(referencePosition, 0);
            if (!Finite(mark.x) || !Finite(mark.y) || !Finite(mark.z) ||
                (mark - Convert(frames[0].positions, 3 * referenceVertex)).magnitude > 0.00001f)
                throw new FormatException("Frame-zero orientation reference mismatch.");

            float low = float.PositiveInfinity;
            float high = float.NegativeInfinity;
            for (int i = 0; i < vertexCount; i++)
            {
                float value = frames[0].positions[3 * i];
                low = Mathf.Min(low, value);
                high = Mathf.Max(high, value);
            }
            if (Mathf.Abs(high - low - frameZeroWidthMeters) > 0.00001f)
                throw new FormatException("Frame-zero scale reference mismatch.");
        }
    }

    [RequireComponent(typeof(MeshFilter), typeof(MeshRenderer))]
    public sealed class ForgePlayback : MonoBehaviour
    {
        public TextAsset clip;
        public bool loop = true;
        public bool previewCamera;
        private MeshCache cache;
        private Mesh mesh;
        private Material fallback;
        private Vector3[] vertices;
        private int[] triangles;
        private float start;

        private void Start()
        {
            try { cache = MeshCache.Parse(clip); }
            catch (Exception error)
            {
                Debug.LogError("FORGE cache: " + error.Message, this);
                enabled = false;
                return;
            }
            vertices = new Vector3[cache.vertexCount];
            mesh = new Mesh { name = "FORGE cloth cache" };
            if (vertices.Length > 65535) mesh.indexFormat = IndexFormat.UInt32;
            mesh.MarkDynamic();
            triangles = cache.UnityTriangles();
            GetComponent<MeshFilter>().sharedMesh = mesh;
            var renderer = GetComponent<MeshRenderer>();
            if (!renderer.sharedMaterial)
            {
                Shader shader = Shader.Find("FORGE/Cloth Preview");
                if (!shader) shader = Shader.Find("Unlit/Color");
                if (shader)
                {
                    fallback = new Material(shader) { color = new Color(.81f, .44f, .22f) };
                    renderer.sharedMaterial = fallback;
                }
            }
            if (previewCamera && !Camera.main)
            {
                var cameraObject = new GameObject("FORGE Preview Camera");
                cameraObject.transform.SetParent(transform, false);
                var camera = cameraObject.AddComponent<Camera>();
                camera.clearFlags = CameraClearFlags.SolidColor;
                camera.backgroundColor = new Color(.08f, .12f, .10f);
                camera.orthographic = true;
                camera.orthographicSize = 2.25f;
                camera.transform.position = transform.TransformPoint(new Vector3(.9f, 2.55f, -6f));
                camera.transform.LookAt(transform.TransformPoint(new Vector3(0, 1.52f, 0)));
            }
            start = Time.time;
            Apply(0);
        }

        private void Update()
        {
            if (cache == null || cache.frameCount < 2) return;
            float time = Time.time - start;
            float duration = cache.frames[cache.frameCount - 1].seconds;
            if (loop && time > duration) time %= duration;
            Apply(Mathf.Min(time, duration));
        }

        private void Apply(float time)
        {
            int low = 0, high = cache.frameCount - 1;
            while (high - low > 1)
            {
                int middle = (low + high) / 2;
                if (cache.frames[middle].seconds <= time) low = middle;
                else high = middle;
            }
            var a = cache.frames[low];
            var b = cache.frames[high];
            float blend = Mathf.InverseLerp(a.seconds, b.seconds, time);
            for (int i = 0; i < vertices.Length; i++)
                vertices[i] = Vector3.LerpUnclamped(MeshCache.Convert(a.positions, i * 3),
                                                    MeshCache.Convert(b.positions, i * 3), blend);
            mesh.vertices = vertices;
            if (triangles != null)
            {
                mesh.SetTriangles(triangles, 0);
                triangles = null;
            }
            mesh.RecalculateBounds();
            mesh.RecalculateNormals();
        }

        private void OnDestroy()
        {
            if (mesh) Destroy(mesh);
            if (fallback) Destroy(fallback);
        }
    }
}
