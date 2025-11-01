#!/bin/bash
# Build script for Ray-enabled container
# This creates a container with Ray pre-installed to avoid bind mount issues

set -e

DEFINITION_FILE="ollama.def"
OUTPUT_SIF="ollama.sif"

echo "=================================="
echo "Building Ray-enabled Container"
echo "=================================="
echo "Definition file: $DEFINITION_FILE"
echo "Output file: $OUTPUT_SIF"
echo ""

# Check if definition file exists
if [ ! -f "$DEFINITION_FILE" ]; then
    echo "Error: Definition file $DEFINITION_FILE not found!"
    exit 1
fi

# Check if user has sudo access (needed for building)
echo "Note: Building containers requires sudo access or fakeroot."
echo "On HPC systems, you may need to:"
echo "1. Build on a system where you have sudo access"
echo "2. Use --fakeroot if available"
echo "3. Request the admin team to build it for you"
echo ""

# Build command options
echo "Build command options:"
echo ""
echo "Option 1 - With sudo (if available):"
echo "  sudo apptainer build $OUTPUT_SIF $DEFINITION_FILE"
echo ""
echo "Option 2 - With fakeroot (if configured):"
echo "  apptainer build --fakeroot $OUTPUT_SIF $DEFINITION_FILE"
echo ""
echo "Option 3 - Remote build (requires Sylabs account):"
echo "  apptainer build --remote $OUTPUT_SIF $DEFINITION_FILE"
echo ""

# Try to build with fakeroot first
echo "Attempting to build with fakeroot..."
if apptainer build --fakeroot "$OUTPUT_SIF" "$DEFINITION_FILE" 2>/dev/null; then
    echo "✓ Container built successfully with fakeroot!"
    echo "Container saved as: $OUTPUT_SIF"
else
    echo "Failed to build with fakeroot."
    echo ""
    echo "Please try one of the following:"
    echo "1. Run: sudo apptainer build $OUTPUT_SIF $DEFINITION_FILE"
    echo "2. Build on a system where you have appropriate permissions"
    echo "3. Contact your HPC admin to build the container"
    echo ""
    echo "The definition file is ready at: $DEFINITION_FILE"
    exit 1
fi

echo ""
echo "=================================="
echo "Build Complete!"
echo "=================================="
echo ""
echo "To use the new container, update your launch script to use:"
echo "  CONTAINER_PATH=\"$(pwd)/$OUTPUT_SIF\""
echo ""
echo "The container includes:"
echo "  - PyTorch 25.08"
echo "  - Ray 2.50.1 with all dependencies"
echo "  - VERL and training dependencies"
echo "  - AWS Libfabric for NCCL"
echo "  - Proper NCCL environment configuration"
echo ""
echo "No bind mounts for Python packages are needed anymore!"