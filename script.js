const canvasElement = document.querySelector("canvas");

if (!navigator.gpu) {
    alert("This browser does not support WebGPU");
    throw new Error("This browser does not support WebGPU");
}

const gpuAdapter = await navigator.gpu.requestAdapter();
if (!gpuAdapter) {
    alert("This device does not have an appropriate GPUAdapter");
    throw new Error("This device does not have an appropriate GPUAdapter");
}

const gpuDevice = await gpuAdapter.requestDevice();

const gpuContext = canvasElement.getContext("webgpu");
const outputFormat = navigator.gpu.getPreferredCanvasFormat();
gpuContext.configure({ device: gpuDevice, format: outputFormat });

const geometry = new Float32Array([
    -0.8, -0.8,
    0.8, -0.8,
    0.8, 0.8,

    -0.8, -0.8,
    0.8, 0.8,
    -0.8, 0.8
]);
const geometryBuffer = gpuDevice.createBuffer({
    label: "Cell geometry",
    size: geometry.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST // a buffer we will use for vertex shader and also will copy data into
});
gpuDevice.queue.writeBuffer(geometryBuffer, 0, geometry);

const GRID_SIZE = 32;
const WORKGROUP_SIZE = 8;
const gridSizeArray = new Float32Array([ GRID_SIZE, GRID_SIZE ]);
const gridSizeUniformBuffer = gpuDevice.createBuffer({
    label: "Grid size uniform buffer",
    size: gridSizeArray.byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST // a buffer we will use for a uniform variable and also will copy data into
});
gpuDevice.queue.writeBuffer(gridSizeUniformBuffer, 0, gridSizeArray);

// we use the "double buffering" technique usually seen for frames, but this time for the simulation state
const cellStateDoubleArray = [
    new Uint32Array(GRID_SIZE * GRID_SIZE),
    new Uint32Array(GRID_SIZE * GRID_SIZE),
]
for (let i = 0; i < cellStateDoubleArray[0].length; i++) {
  cellStateDoubleArray[0][i] = Math.random() > 0.6 ? 1 : 0;
}
// for (let i = 0; i < cellStateDoubleArray[1].length; i+=10) {
//   cellStateDoubleArray[1][i] = 0;
// }
const cellStateDoubleBuffer = [
    gpuDevice.createBuffer({
        label: "Cell state buffer A",
        size: cellStateDoubleArray[0].byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    }),
    gpuDevice.createBuffer({
        label: "Cell state buffer B",
        size: cellStateDoubleArray[1].byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    }),
]
gpuDevice.queue.writeBuffer(cellStateDoubleBuffer[0], 0, cellStateDoubleArray[0]);
gpuDevice.queue.writeBuffer(cellStateDoubleBuffer[1], 0, cellStateDoubleArray[1]);

// describes what bind groups this piepline should expect. Allows both the compute and render pipelines
// to re-use the same resources.
const pipelineLayout = gpuDevice.createPipelineLayout({
        label: "Pipeline layout",
        bindGroupLayouts: [
            gpuDevice.createBindGroupLayout({
                label: "Bind group layout",
                entries: [{
                    binding: 0,
                    visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE,
                    buffer: {}
                }, {
                    binding: 1,
                    visibility: GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE,
                    buffer: { type: "read-only-storage" }
                }, {
                    binding: 2,
                    visibility: GPUShaderStage.COMPUTE,
                    buffer: { type: "storage" }
                }]
            })
        ]
    });

const computeModule = gpuDevice.createShaderModule({
    label: "Cell compute",
    code: `
        @group(0) @binding(0) var<uniform> gridSize: vec2f;

        @group(0) @binding(1) var<storage> cellStateIn: array<u32>;
        @group(0) @binding(2) var<storage, read_write> cellStateOut: array<u32>;

        // converts a x,y location on the grid to a index that can be used on the cell state arrays,
        // ensuring to wrap around if necessary
        fn cellForLocation(cell: vec2u) -> u32 {
            return ((cell.y % u32(gridSize.y)) * u32(gridSize.x)) + (cell.x % u32(gridSize.x));
        }

        // checks if the cell at this location of the grid is active in the input state
        fn cellStateActive(x: u32, y: u32) -> u32 {
            return cellStateIn[cellForLocation(vec2(x, y))];
        }

        @compute
        @workgroup_size(${WORKGROUP_SIZE}, ${WORKGROUP_SIZE})
        fn computeMain(@builtin(global_invocation_id) cellLocation: vec3u) {
            let activeNeighbors = cellStateActive(cellLocation.x + 1, cellLocation.y + 1) + 
                                  cellStateActive(cellLocation.x + 1, cellLocation.y) +
                                  cellStateActive(cellLocation.x + 1, cellLocation.y - 1) +
                                  cellStateActive(cellLocation.x, cellLocation.y - 1) +
                                  cellStateActive(cellLocation.x - 1, cellLocation.y - 1) +
                                  cellStateActive(cellLocation.x - 1, cellLocation.y) +
                                  cellStateActive(cellLocation.x - 1, cellLocation.y + 1) +
                                  cellStateActive(cellLocation.x, cellLocation.y + 1);

            let currentCellIndex = cellForLocation(cellLocation.xy);

            switch activeNeighbors {
                case 2: {
                    cellStateOut[currentCellIndex] = cellStateIn[currentCellIndex];
                }
                case 3: {
                    cellStateOut[currentCellIndex] = 1;
                }
                default: {
                    cellStateOut[currentCellIndex] = 0;
                }
            }
        }
`
});
const computePipeline = gpuDevice.createComputePipeline({
    label: "Compute Pipeline",
    layout: pipelineLayout,
    compute: {
        module: computeModule,
        entrypoint: "computeMain",
    }
});

const shaderModule = gpuDevice.createShaderModule({
    label: "Cell shader",
    code: `
        @group(0) @binding(0) var<uniform> gridSize: vec2f;
        @group(0) @binding(1) var<storage> cellState: array<u32>;

        struct VertexOutput {
            @builtin(position) pos: vec4f,
            @location(0) cellLocation: vec2f,
        };

        @vertex
        fn vertexMain(@location(0) pos: vec2f, @builtin(instance_index) instance: u32) -> VertexOutput {
            // the size of a single square on the grid
            let gridSquareSize = 2 / gridSize; // remember that clip space is from -1 to 1 so width is 2!
            let bottomLeftGridSquare = ((pos + 1) / gridSize) - 1;
            let instanceOffset = vec2f(f32(instance) % gridSize.x, floor(f32(instance) / gridSize.y));

            var out: VertexOutput;
            out.pos = vec4f(bottomLeftGridSquare + (gridSquareSize * instanceOffset), 0, 1) * f32(cellState[instance]);
            out.cellLocation = instanceOffset;
            return out;
        }

        @fragment
        fn fragmentMain(in: VertexOutput) -> @location(0) vec4f {
            let color = in.cellLocation / gridSize;
            // we want at least one channel to work in opposition of the others so we don't end up with any 0,0,0 colored cells
            return vec4f(color, 1 - color.y, 1);
        }
    `
});
const cellRenderPipeline = gpuDevice.createRenderPipeline({
    label: "Cell render pipeline",
    layout: pipelineLayout,
    vertex: {
        module: shaderModule,
        entrypoint: "vertexMain",
        buffers: [{
            // tells the GPU what type of buffer to expect in location 0, we specify the actual buffer contents in the render pass
            arrayStride: 8,
            attributes: [{
                format: "float32x2",
                offset: 0,
                shaderLocation: 0
            }]
        }]
    },
    fragment: {
        module: shaderModule,
        entrypoint: "fragmentMain",
        targets: [{ format: outputFormat }]
    }
});

// Actually describes the bind group contents, we have two bind groups and swap between them
// in the render pass to process each of the two state buffers.
const bindGroups = [
    gpuDevice.createBindGroup({
        label: "Bind group 0 - A",
        layout: computePipeline.getBindGroupLayout(0),
        entries: [{
            binding: 0,
            resource: { buffer: gridSizeUniformBuffer }
        }, {
            binding: 1,
            resource: { buffer: cellStateDoubleBuffer[0] }
        }, {
            binding: 2,
            resource: { buffer: cellStateDoubleBuffer[1] }
        }]
    }),
    gpuDevice.createBindGroup({
        label: "Bind group 0 - B",
        layout: computePipeline.getBindGroupLayout(0),
        entries: [{
            binding: 0,
            resource: { buffer: gridSizeUniformBuffer }
        }, {
            binding: 1,
            resource: { buffer: cellStateDoubleBuffer[1] }
        }, {
            binding: 2,
            resource: { buffer: cellStateDoubleBuffer[0] }
        }]
    }),
];

let step = 0;

setInterval(() => {

    // ConwayCPU();
    const commandBuilder = gpuDevice.createCommandEncoder();

    const computePass = commandBuilder.beginComputePass();
    computePass.setPipeline(computePipeline);
    computePass.setBindGroup(0, bindGroups[step % 2]);
    const workgroupCount = Math.ceil(GRID_SIZE / WORKGROUP_SIZE);
    computePass.dispatchWorkgroups(workgroupCount, workgroupCount);
    computePass.end();

    step++;

    const renderPass = commandBuilder.beginRenderPass({
        colorAttachments: [{
            view: gpuContext.getCurrentTexture().createView(),
            loadOp: "clear",
            clearValue: [0, 0, 0.5, 1],
            storeOp: "store"
        }]
    });

    renderPass.setPipeline(cellRenderPipeline)
    renderPass.setVertexBuffer(0, geometryBuffer)
    renderPass.setBindGroup(0, bindGroups[step % 2]);
    renderPass.draw(geometry.length / 2, GRID_SIZE * GRID_SIZE) // each vertex is 2 coordinates
    renderPass.end();

    gpuDevice.queue.submit([commandBuilder.finish()]);
}, 500);

// a CPU based implementation of the same conway code, using the GPU only to render
function ConwayCPU() {
    const currentStateIndex = step % 2;
    const nextStateIndex = (step + 1) % 2;

    const isCellActive = (x, y) => cellStateDoubleArray[currentStateIndex][Math.abs(((y % GRID_SIZE) * GRID_SIZE) + (x % GRID_SIZE))];
    for (let x = 0; x < GRID_SIZE; x++) {
        for (let y = 0; y < GRID_SIZE; y++) {
            let activeNeighborCount = isCellActive(x, y + 1) +
                isCellActive(x + 1, y + 1) +
                isCellActive(x + 1, y) +
                isCellActive(x + 1, y - 1) +
                isCellActive(x, y - 1) +
                isCellActive(x - 1, y - 1) +
                isCellActive(x - 1, y + 1);

            const isActive = isCellActive(x, y) == 1;

            // any cell with fewer than 2 neighbors becomes inactive
            if (activeNeighborCount < 2) {
                cellStateDoubleArray[nextStateIndex][((y % GRID_SIZE) * GRID_SIZE) + (x % GRID_SIZE)] = 0;
                continue;
            }

            // active cell with two or three neighbors becomes active
            if (isActive && (activeNeighborCount <= 3)) {
                cellStateDoubleArray[nextStateIndex][((y % GRID_SIZE) * GRID_SIZE) + (x % GRID_SIZE)] = 1;
                continue;
            }

            // any inactive cell with exactly three neighbors becomes active.
            if (!isActive && (activeNeighborCount == 3)) {
                cellStateDoubleArray[nextStateIndex][((y % GRID_SIZE) * GRID_SIZE) + (x % GRID_SIZE)] = 1;
                continue;
            }

            // any cell with more than three neighbors becomes inactive.
            cellStateDoubleArray[nextStateIndex][((y % GRID_SIZE) * GRID_SIZE) + (x % GRID_SIZE)] = 0;
        }
    }

    gpuDevice.queue.writeBuffer(cellStateDoubleBuffer[0], 0, cellStateDoubleArray[0]);
    gpuDevice.queue.writeBuffer(cellStateDoubleBuffer[1], 0, cellStateDoubleArray[1]);
}

