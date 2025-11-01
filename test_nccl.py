import os
import torch
import torch.distributed as dist

def test_nccl():
    # Set environment variables
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'

    # Initialize process group
    try:
        if torch.cuda.is_available():
            print(f"CUDA available, device count: {torch.cuda.device_count()}")
            print(f"NCCL version: {torch.cuda.nccl.version()}")

            # Test single-GPU first
            device = torch.device("cuda:0")
            tensor = torch.ones(2, 2).to(device)
            print(f"Single GPU test passed: {tensor}")

            # Try to initialize distributed
            if torch.cuda.device_count() > 1:
                print("\nTrying multi-GPU with NCCL backend...")
                dist.init_process_group(backend='nccl', rank=0, world_size=1)
                print("NCCL initialization successful!")
                dist.destroy_process_group()
            else:
                print("Only 1 GPU available, skipping multi-GPU test")

        else:
            print("CUDA not available")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_nccl()