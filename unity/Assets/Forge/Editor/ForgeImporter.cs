using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Forge
{
    public static class ForgeImporter
    {
        [MenuItem("FORGE/Import Mesh Cache")]
        public static void Import()
        {
            string path = EditorUtility.OpenFilePanel("Import FORGE mesh cache", "", "json");
            if (string.IsNullOrEmpty(path)) return;
            var asset = new TextAsset(File.ReadAllText(path));
            try
            {
                MeshCache.Parse(asset);
                string destination = AssetDatabase.GenerateUniqueAssetPath("Assets/" + Path.GetFileName(path));
                File.Copy(path, destination);
                AssetDatabase.ImportAsset(destination, ImportAssetOptions.ForceSynchronousImport);
                Selection.activeObject = AssetDatabase.LoadAssetAtPath<TextAsset>(destination);
                ValidateSelected();
            }
            catch (System.Exception error) { EditorUtility.DisplayDialog("FORGE", error.Message, "Close"); }
            finally { Object.DestroyImmediate(asset); }
        }

        [MenuItem("FORGE/Verify Selected Cache")]
        public static void ValidateSelected()
        {
            var cache = MeshCache.Parse(Selection.activeObject as TextAsset);
            Debug.Log($"FORGE verified {cache.frameCount} frames, {cache.vertexCount} vertices, " +
                      $"{cache.frameZeroWidthMeters:F4} m width, Unity marker " +
                      MeshCache.Convert(cache.referencePosition, 0));
        }

        public static void VerifyBundled()
        {
            var sample = AssetDatabase.LoadAssetAtPath<TextAsset>("Assets/Forge/CapeSample.forge.json");
            var cache = MeshCache.Parse(sample);
            if (cache.frameCount != 61 || cache.vertexCount != 234 ||
                Mathf.Abs(cache.frameZeroWidthMeters - 2.42f) > .00001f)
                throw new System.FormatException("The bundled cape receipt changed.");
            var scene = EditorSceneManager.OpenScene("Assets/Forge/CapePreview.unity");
            foreach (var root in scene.GetRootGameObjects())
            {
                var player = root.GetComponent<ForgePlayback>();
                if (player && player.clip == sample)
                {
                    Debug.Log("FORGE verified the bundled cache and its playback scene reference.");
                    return;
                }
            }
            throw new System.FormatException("The bundled scene has no matching playback reference.");
        }

        [MenuItem("FORGE/Create Playback Object")]
        public static void CreatePlayer()
        {
            var asset = Selection.activeObject as TextAsset;
            MeshCache.Parse(asset);
            var obj = new GameObject("FORGE Cloth");
            Undo.RegisterCreatedObjectUndo(obj, "Create FORGE Playback");
            var playback = obj.AddComponent<ForgePlayback>();
            playback.clip = asset;
            playback.previewCamera = true;
            EditorSceneManager.MarkSceneDirty(obj.scene);
            Selection.activeGameObject = obj;
        }
    }
}
