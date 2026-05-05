use async_trait::async_trait;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use zeroclaw_api::tool::{Tool, ToolResult};
use zeroclaw_config::policy::SecurityPolicy;

pub struct ComfyUiTool {
    security: Arc<SecurityPolicy>,
    workspace_dir: PathBuf,
    api_url: String,
    poll_interval_ms: u64,
    timeout_secs: u64,
}

impl ComfyUiTool {
    pub fn new(
        security: Arc<SecurityPolicy>,
        workspace_dir: PathBuf,
        api_url: String,
        poll_interval_ms: u64,
        timeout_secs: u64,
    ) -> Self {
        Self {
            security,
            workspace_dir,
            api_url,
            poll_interval_ms,
            timeout_secs,
        }
    }

    fn build_workflow(
        &self,
        prompt: &str,
        width: u64,
        height: u64,
        seed: i64,
        steps: u64,
    ) -> Value {
        let resolved_seed = if seed < 0 {
            // Use UUID randomness for an unpredictable positive seed.
            let bytes = uuid::Uuid::new_v4().into_bytes();
            let n = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
            (n >> 1) as i64 // always positive
        } else {
            seed
        };

        json!({
            "28": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "z_image_turbo_bf16.safetensors",
                    "weight_dtype": "default"
                }
            },
            "30": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen_3_4b.safetensors",
                    "type": "lumina2"
                }
            },
            "29": {
                "class_type": "VAELoader",
                "inputs": {
                    "vae_name": "ae.safetensors"
                }
            },
            "27": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": prompt,
                    "clip": ["30", 0]
                }
            },
            "33": {
                "class_type": "ConditioningZeroOut",
                "inputs": {
                    "conditioning": ["27", 0]
                }
            },
            "13": {
                "class_type": "EmptySD3LatentImage",
                "inputs": {
                    "width": width,
                    "height": height,
                    "batch_size": 1
                }
            },
            "11": {
                "class_type": "ModelSamplingAuraFlow",
                "inputs": {
                    "model": ["28", 0],
                    "shift": 3.0
                }
            },
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["11", 0],
                    "positive": ["27", 0],
                    "negative": ["33", 0],
                    "latent_image": ["13", 0],
                    "seed": resolved_seed,
                    "steps": steps,
                    "cfg": 1.0,
                    "sampler_name": "res_multistep",
                    "scheduler": "simple",
                    "denoise": 1.0
                }
            },
            "8": {
                "class_type": "VAEDecode",
                "inputs": {
                    "samples": ["3", 0],
                    "vae": ["29", 0]
                }
            },
            "9": {
                "class_type": "SaveImage",
                "inputs": {
                    "images": ["8", 0],
                    "filename_prefix": "zeroclaw"
                }
            }
        })
    }

    async fn submit_prompt(
        &self,
        client: &reqwest::Client,
        workflow: Value,
    ) -> anyhow::Result<String> {
        let body = json!({ "prompt": workflow });
        let response = client
            .post(format!("{}/prompt", self.api_url))
            .json(&body)
            .send()
            .await?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            anyhow::bail!("ComfyUI /prompt returned {}: {}", status, text);
        }

        let result: Value = response.json().await?;
        result["prompt_id"]
            .as_str()
            .map(String::from)
            .ok_or_else(|| anyhow::anyhow!("No prompt_id in ComfyUI response"))
    }

    async fn poll_completion(
        &self,
        client: &reqwest::Client,
        prompt_id: &str,
    ) -> anyhow::Result<String> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(self.timeout_secs);
        let interval = Duration::from_millis(self.poll_interval_ms);

        loop {
            if tokio::time::Instant::now() > deadline {
                anyhow::bail!(
                    "Timed out after {}s waiting for prompt {}",
                    self.timeout_secs,
                    prompt_id
                );
            }

            let response = client
                .get(format!("{}/history/{}", self.api_url, prompt_id))
                .send()
                .await?;

            if response.status().is_success() {
                let history: Value = response.json().await?;
                if let Some(entry) = history.get(prompt_id) {
                    let completed = entry
                        .pointer("/status/completed")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);

                    if completed {
                        let filename = entry
                            .pointer("/outputs/9/images/0/filename")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| {
                                anyhow::anyhow!(
                                    "No output image found in history for prompt {prompt_id}"
                                )
                            })?
                            .to_string();
                        return Ok(filename);
                    }
                }
            }

            tokio::time::sleep(interval).await;
        }
    }

    async fn download_image(
        &self,
        client: &reqwest::Client,
        filename: &str,
    ) -> anyhow::Result<Vec<u8>> {
        let url = format!(
            "{}/view?filename={}&subfolder=&type=output",
            self.api_url,
            urlencoding::encode(filename)
        );
        let response = client.get(&url).send().await?;

        if !response.status().is_success() {
            anyhow::bail!("ComfyUI /view returned {}", response.status());
        }

        Ok(response.bytes().await?.to_vec())
    }
}

#[async_trait]
impl Tool for ComfyUiTool {
    fn name(&self) -> &str {
        "comfyui_image_gen"
    }

    fn description(&self) -> &str {
        "Generate an image using the local ComfyUI server (Z-Image-Turbo model). \
        Submits a generation job, waits for completion, downloads the result, and \
        saves it to the workspace images/ directory. Returns the path to the saved image."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Text description of the image to generate"
                },
                "width": {
                    "type": "integer",
                    "description": "Image width in pixels (must be a multiple of 8)",
                    "default": 1024
                },
                "height": {
                    "type": "integer",
                    "description": "Image height in pixels (must be a multiple of 8)",
                    "default": 1024
                },
                "seed": {
                    "type": "integer",
                    "description": "Random seed for reproducibility (-1 = random)",
                    "default": -1
                },
                "steps": {
                    "type": "integer",
                    "description": "Number of sampling steps (1–50)",
                    "default": 4
                }
            },
            "required": ["prompt"]
        })
    }

    async fn execute(&self, args: serde_json::Value) -> anyhow::Result<ToolResult> {
        let prompt = match args.get("prompt").and_then(|v| v.as_str()) {
            Some(p) if !p.trim().is_empty() => p.to_string(),
            _ => {
                return Ok(ToolResult {
                    success: false,
                    output: String::new(),
                    error: Some("Missing or empty 'prompt' parameter".into()),
                });
            }
        };

        let width = args.get("width").and_then(|v| v.as_u64()).unwrap_or(1024);
        let height = args.get("height").and_then(|v| v.as_u64()).unwrap_or(1024);
        let seed = args.get("seed").and_then(|v| v.as_i64()).unwrap_or(-1);
        let steps = args.get("steps").and_then(|v| v.as_u64()).unwrap_or(4);

        if !width.is_multiple_of(8) {
            return Ok(ToolResult {
                success: false,
                output: String::new(),
                error: Some(format!("Width {width} must be a multiple of 8")),
            });
        }
        if !height.is_multiple_of(8) {
            return Ok(ToolResult {
                success: false,
                output: String::new(),
                error: Some(format!("Height {height} must be a multiple of 8")),
            });
        }
        if steps == 0 || steps > 50 {
            return Ok(ToolResult {
                success: false,
                output: String::new(),
                error: Some(format!("Steps {steps} must be between 1 and 50")),
            });
        }

        if !self.security.can_act() {
            return Ok(ToolResult {
                success: false,
                output: String::new(),
                error: Some("Action blocked: autonomy is read-only".into()),
            });
        }
        if !self.security.record_action() {
            return Ok(ToolResult {
                success: false,
                output: String::new(),
                error: Some("Action blocked: rate limit exceeded".into()),
            });
        }

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()?;

        let workflow = self.build_workflow(&prompt, width, height, seed, steps);
        let prompt_id = match self.submit_prompt(&client, workflow).await {
            Ok(id) => id,
            Err(e) => {
                return Ok(ToolResult {
                    success: false,
                    output: String::new(),
                    error: Some(format!("Failed to submit job to ComfyUI: {e}")),
                });
            }
        };

        tracing::info!(prompt_id = %prompt_id, "ComfyUI job submitted");

        let filename = match self.poll_completion(&client, &prompt_id).await {
            Ok(f) => f,
            Err(e) => {
                return Ok(ToolResult {
                    success: false,
                    output: String::new(),
                    error: Some(format!("ComfyUI job failed: {e}")),
                });
            }
        };

        let image_bytes = match self.download_image(&client, &filename).await {
            Ok(b) => b,
            Err(e) => {
                return Ok(ToolResult {
                    success: false,
                    output: String::new(),
                    error: Some(format!("Failed to download image: {e}")),
                });
            }
        };

        let images_dir = self.workspace_dir.join("images");
        if let Err(e) = std::fs::create_dir_all(&images_dir) {
            return Ok(ToolResult {
                success: false,
                output: String::new(),
                error: Some(format!("Failed to create images/ directory: {e}")),
            });
        }

        // Strip any path components from the server-supplied filename to prevent traversal.
        let safe_name = PathBuf::from(&filename)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| filename.clone());

        let dest = images_dir.join(&safe_name);
        if let Err(e) = std::fs::write(&dest, &image_bytes) {
            return Ok(ToolResult {
                success: false,
                output: String::new(),
                error: Some(format!("Failed to save image: {e}")),
            });
        }

        let dest_str = dest.display().to_string();
        tracing::info!(path = %dest_str, bytes = image_bytes.len(), "ComfyUI image saved");

        Ok(ToolResult {
            success: true,
            output: format!(
                "Image generated successfully.\nPrompt ID: {prompt_id}\nSaved to: {dest_str}\nSize: {} bytes",
                image_bytes.len()
            ),
            error: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zeroclaw_config::autonomy::AutonomyLevel;
    use zeroclaw_config::policy::SecurityPolicy;

    fn supervised_tool() -> ComfyUiTool {
        let security = Arc::new(SecurityPolicy {
            autonomy: AutonomyLevel::Supervised,
            ..SecurityPolicy::default()
        });
        ComfyUiTool::new(
            security,
            PathBuf::from("/tmp/zeroclaw-test"),
            "http://localhost:8188".into(),
            2000,
            300,
        )
    }

    #[test]
    fn name_is_comfyui_image_gen() {
        assert_eq!(supervised_tool().name(), "comfyui_image_gen");
    }

    #[test]
    fn schema_requires_prompt() {
        let schema = supervised_tool().parameters_schema();
        let required = schema["required"].as_array().unwrap();
        assert!(required.iter().any(|v| v.as_str() == Some("prompt")));
    }

    #[test]
    fn workflow_injects_prompt_and_dimensions() {
        let tool = supervised_tool();
        let wf = tool.build_workflow("a cat", 512, 768, 42, 6);
        assert_eq!(wf["27"]["inputs"]["text"].as_str().unwrap(), "a cat");
        assert_eq!(wf["13"]["inputs"]["width"].as_u64().unwrap(), 512);
        assert_eq!(wf["13"]["inputs"]["height"].as_u64().unwrap(), 768);
        assert_eq!(wf["3"]["inputs"]["seed"].as_i64().unwrap(), 42);
        assert_eq!(wf["3"]["inputs"]["steps"].as_u64().unwrap(), 6);
    }

    #[test]
    fn workflow_randomizes_negative_seed() {
        let tool = supervised_tool();
        let wf = tool.build_workflow("test", 1024, 1024, -1, 4);
        assert!(wf["3"]["inputs"]["seed"].as_i64().unwrap() >= 0);
    }

    #[test]
    fn workflow_preserves_model_names() {
        let tool = supervised_tool();
        let wf = tool.build_workflow("x", 1024, 1024, 1, 4);
        assert_eq!(
            wf["28"]["inputs"]["unet_name"].as_str().unwrap(),
            "z_image_turbo_bf16.safetensors"
        );
        assert_eq!(
            wf["30"]["inputs"]["clip_name"].as_str().unwrap(),
            "qwen_3_4b.safetensors"
        );
        assert_eq!(
            wf["29"]["inputs"]["vae_name"].as_str().unwrap(),
            "ae.safetensors"
        );
    }

    #[tokio::test]
    async fn rejects_missing_prompt() {
        let result = supervised_tool().execute(json!({})).await.unwrap();
        assert!(!result.success);
        assert!(result.error.unwrap().contains("prompt"));
    }

    #[tokio::test]
    async fn rejects_whitespace_only_prompt() {
        let result = supervised_tool()
            .execute(json!({"prompt": "   "}))
            .await
            .unwrap();
        assert!(!result.success);
        assert!(result.error.unwrap().contains("prompt"));
    }

    #[tokio::test]
    async fn rejects_width_not_multiple_of_8() {
        let result = supervised_tool()
            .execute(json!({"prompt": "cat", "width": 100}))
            .await
            .unwrap();
        assert!(!result.success);
        assert!(result.error.unwrap().contains("multiple of 8"));
    }

    #[tokio::test]
    async fn rejects_height_not_multiple_of_8() {
        let result = supervised_tool()
            .execute(json!({"prompt": "cat", "height": 103}))
            .await
            .unwrap();
        assert!(!result.success);
        assert!(result.error.unwrap().contains("multiple of 8"));
    }

    #[tokio::test]
    async fn rejects_zero_steps() {
        let result = supervised_tool()
            .execute(json!({"prompt": "cat", "steps": 0}))
            .await
            .unwrap();
        assert!(!result.success);
        assert!(result.error.unwrap().contains("Steps"));
    }

    #[tokio::test]
    async fn rejects_steps_above_50() {
        let result = supervised_tool()
            .execute(json!({"prompt": "cat", "steps": 51}))
            .await
            .unwrap();
        assert!(!result.success);
        assert!(result.error.unwrap().contains("Steps"));
    }

    #[tokio::test]
    async fn blocked_in_readonly_mode() {
        let security = Arc::new(SecurityPolicy {
            autonomy: AutonomyLevel::ReadOnly,
            ..SecurityPolicy::default()
        });
        let tool = ComfyUiTool::new(
            security,
            PathBuf::from("/tmp"),
            "http://localhost:8188".into(),
            2000,
            300,
        );
        let result = tool.execute(json!({"prompt": "cat"})).await.unwrap();
        assert!(!result.success);
        assert!(result.error.unwrap().contains("read-only"));
    }

    #[tokio::test]
    async fn blocked_when_rate_limited() {
        let security = Arc::new(SecurityPolicy {
            max_actions_per_hour: 0,
            ..SecurityPolicy::default()
        });
        let tool = ComfyUiTool::new(
            security,
            PathBuf::from("/tmp"),
            "http://localhost:8188".into(),
            2000,
            300,
        );
        let result = tool.execute(json!({"prompt": "cat"})).await.unwrap();
        assert!(!result.success);
        assert!(result.error.unwrap().contains("rate limit"));
    }
}
