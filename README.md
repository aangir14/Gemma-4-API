---
title: Gemma 4 E2B API
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
---

# Gemma 4 E2B Text Generation API

This Space provides a REST API for text generation using Google's Gemma 4 E2B model with support for log probabilities.

## API Endpoints

- `GET /` - API information
- `GET /health` - Health check
- `POST /generate` - Generate text

## Example Usage

```bash
curl -X POST "https://YOUR_USERNAME-gemma-4-api.hf.space/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain quantum computing in simple terms:",
    "max_tokens": 100,
    "temperature": 0.7,
    "return_logprobs": true,
    "top_logprobs": 3
  }'
```