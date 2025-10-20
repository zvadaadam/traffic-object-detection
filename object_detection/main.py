import sys
sys.path.append('/home/zvadaada/traffic-object-detection/')

import tensorflow as tf
import os
from tensorflow.python import debug as tf_debug
from object_detection.config.config_reader import ConfigReader
from object_detection.dataset.udacity_object_dataset import UdacityObjectDataset
from object_detection.model.YOLO import YOLO
from object_detection.model.darknet53 import DarkNet53
from object_detection.model.darknet19 import DarkNet19
from object_detection.trainer.object_trainer import ObjectTrainer
from tensorflow.python.client import timeline


def main_train(config: ConfigReader):

    dataset = UdacityObjectDataset(config)

    #darknet = DarkNet53(config)
    darknet = DarkNet19(config)
    model = YOLO(darknet, config)

    # Optimize GPU configuration for maximum performance
    tf_config = tf.ConfigProto()
    tf_config.gpu_options.allow_growth = True  # Dynamically allocate GPU memory as needed
    #tf_config.gpu_options.per_process_gpu_memory_fraction = 0.4

    # Enable XLA (Accelerated Linear Algebra) JIT compilation for faster execution
    # This can provide 10-30% speedup by fusing operations
    tf_config.graph_options.optimizer_options.global_jit_level = tf.OptimizerOptions.ON_1

    # Optimize thread settings for data pipeline parallelism
    tf_config.intra_op_parallelism_threads = 0  # Let TF auto-tune
    tf_config.inter_op_parallelism_threads = 0  # Let TF auto-tune

    with tf.Session(config=tf_config) as session:

        #session = tf_debug.TensorBoardDebugWrapperSession(session, 'prga-004810.rad.int.avast.com:6064', send_traceback_and_source_code=False)

        # Profiling disabled by default for better performance
        # Set enable_profiling=True only for debugging/profiling
        enable_profiling = False

        trainer = ObjectTrainer(session, model, dataset, config, enable_profiling=enable_profiling)

        trainer.train()

        # Create timeline only if profiling was enabled
        if enable_profiling and trainer.run_metadata:
            fetched_timeline = timeline.Timeline(trainer.run_metadata.step_stats)
            chrome_trace = fetched_timeline.generate_chrome_trace_format()
            with open('timeline_01.json', 'w') as f:
                f.write(chrome_trace)


if __name__ == '__main__':

    #config_path = '/home/zvadaada/traffic-object-detection/config/test.yml'
    config_path = '/Users/adam.zvada/Documents/Dev/object-detection/config/test.yml'
    # config_path = '/home/adam.zvada/dev/object-detection/config/test.yml'

    main_train(ConfigReader(config_path))
