import os
import re
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

class LogPreprocessor:
    def __init__(self, config_path: str = "drain3.ini"):
        config = TemplateMinerConfig()
        if os.path.exists(config_path):
            config.load(config_path)
        else:
            config.profiling_enabled = False
        self.template_miner = TemplateMiner(config=config)
        
    def process_log(self, log_line: str):
        # Clean timestamp/ip prefixes if needed
        clean_line = log_line.strip()
        result = self.template_miner.add_log_message(clean_line)
        template_str = result.get("template_mined", clean_line)
        cluster_id = result.get("cluster_id", 0)
        params = self.template_miner.extract_parameters(template_str, clean_line) or []
        
        return {
            "template": template_str,
            "cluster_id": cluster_id,
            "parameters": [p.value for p in params] if hasattr(params[0] if params else None, 'value') else params,
            "token_count": len(clean_line.split())
        }
