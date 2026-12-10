# 1. One-time Hugging Face login (gives access to meta-models)
#    You're already logged in on this host, so skip it here.
hf auth login

Also, install cargo. Use any means, but rustup is recomended:

```
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

# 2. Install: creates the venv, the patched AITER and sglang (muse-spark) in this folder
./install.sh

# 3. Download the weights: 1.6 TB base + 9.8 GB draft (resumable; ends with a completeness check)
./download_models.sh

# 4. Serve on port 30000 (all 8 GPUs)
./serve.sh
