// Frost Studio Unity 6 Headless GPU Automation Hook
// Injected temporarily into Assets/Editor/FrostUnityWorker/ during built-in
// compile, build, GPU lightmap bake, and 3D camera/Timeline render jobs.
#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Playables;
using UnityEngine.SceneManagement;

namespace FrostUnityWorker
{
    public static class FrostUnityAutomation
    {
        private static string GetArg(string name, string fallback = "")
        {
            var args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++)
            {
                if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase))
                {
                    return args[i + 1];
                }
            }
            return fallback;
        }

        private static int GetIntArg(string name, int fallback)
        {
            var raw = GetArg(name, "");
            return int.TryParse(raw, out int value) ? value : fallback;
        }

        private static float GetFloatArg(string name, float fallback)
        {
            var raw = GetArg(name, "");
            return float.TryParse(raw, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out float value)
                ? value
                : fallback;
        }

        private static bool GetBoolArg(string name, bool fallback)
        {
            var raw = GetArg(name, "");
            if (string.IsNullOrEmpty(raw)) return fallback;
            return raw.Equals("true", StringComparison.OrdinalIgnoreCase) || raw == "1";
        }

        private static string ResolveScenePath()
        {
            var explicitScene = GetArg("-frostScene", "");
            if (!string.IsNullOrEmpty(explicitScene) && File.Exists(explicitScene))
            {
                return explicitScene;
            }

            foreach (var s in EditorBuildSettings.scenes)
            {
                if (s.enabled && !string.IsNullOrEmpty(s.path) && File.Exists(s.path))
                {
                    return s.path;
                }
            }

            var guids = AssetDatabase.FindAssets("t:Scene", new[] { "Assets" });
            if (guids.Length > 0)
            {
                return AssetDatabase.GUIDToAssetPath(guids[0]);
            }

            return "";
        }

        public static void CompileCheck()
        {
            Console.WriteLine("FROST_UNITY_PHASE compiling");
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            if (EditorUtility.scriptCompilationFailed)
            {
                Console.Error.WriteLine("FROST_UNITY_ERROR Script compilation failed.");
                EditorApplication.Exit(1);
                return;
            }
            Console.WriteLine("FROST_UNITY_COMPILE_OK");
            EditorApplication.Exit(0);
        }

        public static void PerformBuild()
        {
            Console.WriteLine("FROST_UNITY_PHASE building");
            var targetName = GetArg("-frostBuildTarget", "StandaloneLinux64");
            var outputPath = GetArg("-frostOutputPath", "Builds/Game");
            var backendName = GetArg("-frostScriptingBackend", "");
            var devBuild = GetBoolArg("-frostDevBuild", false);
            var scenesCsv = GetArg("-frostScenes", "");

            if (!Enum.TryParse(targetName, true, out BuildTarget buildTarget))
            {
                Console.Error.WriteLine($"FROST_UNITY_ERROR Unsupported build target: {targetName}");
                EditorApplication.Exit(1);
                return;
            }

            var targetGroup = BuildPipeline.GetBuildTargetGroup(buildTarget);
            var namedTarget = NamedBuildTarget.FromBuildTargetGroup(targetGroup);

            if (!string.IsNullOrEmpty(backendName))
            {
                if (backendName.Equals("IL2CPP", StringComparison.OrdinalIgnoreCase))
                {
                    PlayerSettings.SetScriptingBackend(namedTarget, ScriptingImplementation.IL2CPP);
                }
                else if (backendName.Equals("Mono", StringComparison.OrdinalIgnoreCase))
                {
                    PlayerSettings.SetScriptingBackend(namedTarget, ScriptingImplementation.Mono2x);
                }
            }

            string[] scenes;
            if (!string.IsNullOrEmpty(scenesCsv))
            {
                scenes = scenesCsv.Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries)
                    .Select(s => s.Trim())
                    .Where(File.Exists)
                    .ToArray();
            }
            else
            {
                scenes = EditorBuildSettings.scenes
                    .Where(s => s.enabled && File.Exists(s.path))
                    .Select(s => s.path)
                    .ToArray();
            }

            if (scenes.Length == 0)
            {
                var fallbackScene = ResolveScenePath();
                if (!string.IsNullOrEmpty(fallbackScene))
                {
                    scenes = new[] { fallbackScene };
                }
            }

            if (scenes.Length == 0)
            {
                Console.Error.WriteLine("FROST_UNITY_ERROR No valid Unity scenes found to build.");
                EditorApplication.Exit(1);
                return;
            }

            var outDir = Path.GetDirectoryName(outputPath);
            if (!string.IsNullOrEmpty(outDir))
            {
                Directory.CreateDirectory(outDir);
            }

            var options = BuildOptions.None;
            if (devBuild)
            {
                options |= BuildOptions.Development | BuildOptions.AllowDebugging;
            }

            var buildPlayerOptions = new BuildPlayerOptions
            {
                scenes = scenes,
                locationPathName = outputPath,
                target = buildTarget,
                targetGroup = targetGroup,
                options = options,
            };

            Console.WriteLine($"FROST_UNITY_BUILD_START target={buildTarget} scenes={scenes.Length} output={outputPath}");
            BuildReport report = BuildPipeline.BuildPlayer(buildPlayerOptions);
            BuildSummary summary = report.summary;

            Console.WriteLine(
                $"FROST_UNITY_BUILD_RESULT result={summary.result} size={summary.totalSize} errors={summary.totalErrors} warnings={summary.totalWarnings} seconds={summary.totalTime.TotalSeconds:F2}"
            );

            if (summary.result != BuildResult.Succeeded)
            {
                EditorApplication.Exit(1);
                return;
            }

            EditorApplication.Exit(0);
        }

        public static void BakeLightmaps()
        {
            Console.WriteLine("FROST_UNITY_PHASE baking");
            var scenePath = ResolveScenePath();
            var exportDir = GetArg("-frostExportDir", "");
            var lightmapSize = GetIntArg("-frostLightmapSize", 1024);
            var directSamples = GetIntArg("-frostDirectSamples", 32);
            var indirectSamples = GetIntArg("-frostIndirectSamples", 128);
            var bounces = GetIntArg("-frostLightBounces", 2);

            if (string.IsNullOrEmpty(scenePath))
            {
                Console.Error.WriteLine("FROST_UNITY_ERROR No scene found for GPU lightmap baking.");
                EditorApplication.Exit(1);
                return;
            }

            Console.WriteLine($"FROST_UNITY_BAKE_SCENE {scenePath}");
            var scene = EditorSceneManager.OpenScene(scenePath, OpenSceneMode.Single);

            LightingSettings settings;
            if (!Lightmapping.TryGetLightingSettings(out settings) || settings == null)
            {
                settings = new LightingSettings();
                Lightmapping.lightingSettings = settings;
            }

            // Force NVIDIA RTX Progressive GPU Lightmapper + OptiX denoiser
            settings.lightmapper = LightingSettings.Lightmapper.ProgressiveGPU;
            settings.lightmapMaxSize = lightmapSize;
            settings.directSampleCount = directSamples;
            settings.indirectSampleCount = indirectSamples;
            settings.maxBounces = bounces;
            settings.denoiserTypeDirect = LightingSettings.DenoiserType.Optix;
            settings.denoiserTypeIndirect = LightingSettings.DenoiserType.Optix;
            settings.denoiserTypeAO = LightingSettings.DenoiserType.Optix;

            Console.WriteLine(
                $"FROST_UNITY_BAKE_CONFIG lightmapper=ProgressiveGPU size={lightmapSize} direct={directSamples} indirect={indirectSamples} bounces={bounces}"
            );

            bool baked = Lightmapping.Bake();
            if (!baked)
            {
                Console.Error.WriteLine("FROST_UNITY_ERROR Lightmapping.Bake() returned false.");
                EditorApplication.Exit(1);
                return;
            }

            EditorSceneManager.SaveScene(scene);
            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();

            if (!string.IsNullOrEmpty(exportDir))
            {
                Directory.CreateDirectory(exportDir);
                var sceneDir = Path.GetDirectoryName(scenePath) ?? "Assets";
                var sceneName = Path.GetFileNameWithoutExtension(scenePath);
                var lightmapFolder = Path.Combine(sceneDir, sceneName);

                // Copy updated scene file and its .meta
                CopyRelativeFile(scenePath, exportDir);
                CopyRelativeFile(scenePath + ".meta", exportDir);

                // Copy Unity generated lightmap folder (LightingData.asset, Lightmap-*.exr, etc.)
                if (Directory.Exists(lightmapFolder))
                {
                    foreach (var file in Directory.GetFiles(lightmapFolder, "*", SearchOption.AllDirectories))
                    {
                        CopyRelativeFile(file, exportDir);
                    }
                }
            }

            Console.WriteLine("FROST_UNITY_BAKE_OK");
            EditorApplication.Exit(0);
        }

        public static void RenderScene()
        {
            Console.WriteLine("FROST_UNITY_PHASE rendering");
            var scenePath = ResolveScenePath();
            var cameraName = GetArg("-frostCamera", "");
            var framesDir = GetArg("-frostFramesDir", "Temp/FrostFrames");
            var width = GetIntArg("-frostWidth", 1920);
            var height = GetIntArg("-frostHeight", 1080);
            var fps = Math.Max(1, GetIntArg("-frostFps", 30));
            var frameStart = Math.Max(0, GetIntArg("-frostFrameStart", 1));
            var frameEnd = Math.Max(frameStart, GetIntArg("-frostFrameEnd", frameStart));
            var msaa = GetIntArg("-frostMsaa", 4);
            var orbitDegrees = GetFloatArg("-frostOrbitDegrees", 0f);

            if (string.IsNullOrEmpty(scenePath))
            {
                Console.Error.WriteLine("FROST_UNITY_ERROR No scene found to render.");
                EditorApplication.Exit(1);
                return;
            }

            Directory.CreateDirectory(framesDir);
            EditorSceneManager.OpenScene(scenePath, OpenSceneMode.Single);

            Camera cam = null;
            if (!string.IsNullOrEmpty(cameraName))
            {
                var go = GameObject.Find(cameraName);
                if (go != null) cam = go.GetComponent<Camera>();
            }
            if (cam == null) cam = Camera.main;
            if (cam == null)
            {
                cam = UnityEngine.Object.FindFirstObjectByType<Camera>();
            }
            if (cam == null)
            {
                var camObj = new GameObject("FrostAutoCamera");
                cam = camObj.AddComponent<Camera>();
                cam.transform.position = new Vector3(0f, 3f, -8f);
                cam.transform.LookAt(Vector3.zero);
            }

            Console.WriteLine(
                $"FROST_UNITY_GPU_DEVICE device={SystemInfo.graphicsDeviceName} api={SystemInfo.graphicsDeviceType} vramMB={SystemInfo.graphicsMemorySize}"
            );

            var directors = UnityEngine.Object.FindObjectsByType<PlayableDirector>(FindObjectsSortMode.None);
            var totalFrames = Math.Max(1, frameEnd - frameStart + 1);
            var orbitStartPos = cam.transform.position;
            var orbitTarget = Vector3.zero;
            var orbitOffset = orbitStartPos - orbitTarget;

            var rtDesc = new RenderTextureDescriptor(width, height, RenderTextureFormat.ARGB32, 24)
            {
                msaaSamples = Math.Max(1, msaa),
                sRGB = true,
            };
            var rt = new RenderTexture(rtDesc);
            rt.Create();

            var tex = new Texture2D(width, height, TextureFormat.RGB24, false);
            var prevTarget = cam.targetTexture;
            var prevActive = RenderTexture.active;

            try
            {
                cam.targetTexture = rt;
                int rendered = 0;

                for (int frame = frameStart; frame <= frameEnd; frame++)
                {
                    double timeSec = (frame - frameStart) / (double)fps;
                    foreach (var director in directors)
                    {
                        if (director != null && director.playableAsset != null)
                        {
                            director.time = timeSec;
                            director.Evaluate();
                        }
                    }

                    if (Math.Abs(orbitDegrees) > 0.001f && totalFrames > 1)
                    {
                        float t = (frame - frameStart) / (float)(totalFrames - 1);
                        var rotated = Quaternion.Euler(0f, orbitDegrees * t, 0f) * orbitOffset;
                        cam.transform.position = orbitTarget + rotated;
                        cam.transform.LookAt(orbitTarget);
                    }

                    cam.Render();
                    RenderTexture.active = rt;
                    tex.ReadPixels(new Rect(0, 0, width, height), 0, 0, false);
                    tex.Apply(false, false);

                    byte[] pngBytes = tex.EncodeToPNG();
                    var outFile = Path.Combine(framesDir, $"frame_{rendered + 1:D06}.png");
                    File.WriteAllBytes(outFile, pngBytes);

                    rendered++;
                    Console.WriteLine($"FROST_UNITY_PROGRESS frame={rendered} total={totalFrames}");
                }
            }
            finally
            {
                cam.targetTexture = prevTarget;
                RenderTexture.active = prevActive;
                rt.Release();
                UnityEngine.Object.DestroyImmediate(rt);
                UnityEngine.Object.DestroyImmediate(tex);
            }

            Console.WriteLine("FROST_UNITY_RENDER_OK");
            EditorApplication.Exit(0);
        }

        private static void CopyRelativeFile(string relativePath, string exportRoot)
        {
            if (!File.Exists(relativePath)) return;
            var cleanRel = relativePath.Replace('\\', '/').TrimStart('/');
            var dest = Path.Combine(exportRoot, cleanRel);
            var destDir = Path.GetDirectoryName(dest);
            if (!string.IsNullOrEmpty(destDir))
            {
                Directory.CreateDirectory(destDir);
            }
            File.Copy(relativePath, dest, overwrite: true);
        }
    }
}
#endif
