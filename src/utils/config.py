import yaml
import argparse
import os
from collections import deque

def load_config(config_path: str):
    """Loads a YAML config file, handling imports."""
    config_dir = os.path.dirname(config_path)
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Handle imports
    if 'imports' in config:
        imports_queue = deque(config.pop('imports'))
        base_configs = []
        
        while imports_queue:
            import_path = imports_queue.popleft()
            full_import_path = os.path.join(config_dir, import_path)
            
            with open(full_import_path, 'r') as f:
                base_config = yaml.safe_load(f)
            
            # If the base config also has imports, add them to the queue
            if 'imports' in base_config:
                new_imports = base_config.pop('imports')
                for new_import in reversed(new_imports):
                    imports_queue.appendleft(new_import)
            
            base_configs.append(base_config)
        
        # Merge base configs first, then the main config
        merged_config = {}
        for base_config in base_configs:
            deep_update(merged_config, base_config)
        deep_update(merged_config, config)
        config = merged_config

    return config

def deep_update(d, u):
    """Recursively update dictionary d with values from u."""
    for k, v in u.items():
        if isinstance(v, dict):
            d[k] = deep_update(d.get(k, {}), v)
        else:
            d[k] = v
    return d

def get_config_from_args():
    """Parses command line arguments to get the config file path."""
    parser = argparse.ArgumentParser(description="TexTok Training")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the training YAML config file."
    )
    # TODO: Add command-line overrides for config keys
    args = parser.parse_args()
    
    config = load_config(args.config)
    return config