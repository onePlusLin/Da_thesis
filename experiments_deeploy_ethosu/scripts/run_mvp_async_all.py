import sys, os, copy
import numpy as np
sys.path.insert(0, "/app/Deeploy/DeeployTest")
import Deeploy.Targets.PULPOpen.DMA.L3Dma as _l3dma_mod
_l3dma_mod.l3DmaHack = _l3dma_mod.L3Dma()
print("[MVP-AsyncL3] Replaced l3DmaHack with TRUE ASYNC L3Dma()!")
import testMVP

from Deeploy.CommonExtensions.OptimizationPasses.PassClasses import SequentialPass
from Deeploy.DeeployTypes import NetworkContext, VariableBuffer, ConstantBuffer, TransientBuffer, CodeSnippet, CodeGenVerbosity, _ReferenceBuffer
from Deeploy.AbstractDataTypes import VoidType, PointerClass
from Deeploy.MemoryLevelExtension.MemoryLevels import MemoryHierarchy, MemoryLevel
from Deeploy.TilingExtension.TilerExtension import Tiler
from Deeploy.TilingExtension.TileConstraint import TileConstraint
from Deeploy.TilingExtension.TilingCodegen import HyperRectangle, AbsoluteHyperRectangle, calculateFlatOffset, stridesFromShape
from Deeploy.TilingExtension.CodeTransformationPasses.SingleBufferingTilingCodeGeneration import SingleBufferingTilingCodeGeneration
from Deeploy.TilingExtension.CodeTransformationPasses.TilingHoistingMixIn import dictOfArrays
from Deeploy.DeeployTypes import NodeTemplate

# =====================================================================
# Patch 1: Weight-Activation Decoupled Memory Level Annotation
#   - ConstantBuffer (large weights / params) -> defaultMemLevel (L3)
#   - VariableBuffer / TransientBuffer (activations) -> L2
#   - Preserve any already-annotated memoryLevel (e.g., L1, IO, arenas)
# =====================================================================
class DecoupledMemoryLevelPass(SequentialPass):
    def __init__(self, memoryHierarchy):
        super().__init__()
        self.memoryHierarchy = memoryHierarchy

    def apply(self, ctxt: NetworkContext, graph):
        act_cnt, const_cnt, other_cnt = 0, 0, 0
        for buf in {**ctxt.localObjects, **ctxt.globalObjects}.values():
            if hasattr(buf, "_memoryLevel"):
                continue
            if isinstance(buf, ConstantBuffer):
                buf._memoryLevel = self.memoryHierarchy.getDefaultMemoryLevel().name
                const_cnt += 1
            elif isinstance(buf, (VariableBuffer, TransientBuffer)):
                buf._memoryLevel = "L2"
                act_cnt += 1
            else:
                buf._memoryLevel = "L2"
                other_cnt += 1
        print(f"[MVP-ActL2] Variable/Transient->L2: {act_cnt} | ConstantBuffers->L3: {const_cnt} | Others: {other_cnt}")
        return ctxt, graph

testMVP.AnnotateDefaultMemoryLevel = DecoupledMemoryLevelPass

# =====================================================================
# Patch 2: Fix Deeploy Tiler.computeMemoryMap outer/inner arena overlap
#   When a memory level (L2) holds BOTH outer (live graph activations)
#   and inner (L3->L2 tiling buffers), shift inner blocks past outerMax.
# =====================================================================
_orig_computeMemoryMap = Tiler.computeMemoryMap
def _patched_computeMemoryMap(self, ctxt, tilingSolution):
    for key in self.innerMemoryScheduler.memoryMap.keys():
        outerMax = 0
        for blockList in self.outerMemoryScheduler.memoryMap[key]:
            for blk in blockList:
                if getattr(blk, "_addrSpace", None) is not None:
                    outerMax = max(outerMax, blk._addrSpace[1])
        if outerMax > 0:
            shifted = set()
            innerMaxBefore = 0
            for blockList in self.innerMemoryScheduler.memoryMap[key]:
                for blk in blockList:
                    if id(blk) not in shifted and getattr(blk, "_addrSpace", None) is not None:
                        innerMaxBefore = max(innerMaxBefore, blk._addrSpace[1])
                        blk._addrSpace = (blk._addrSpace[0] + outerMax, blk._addrSpace[1] + outerMax)
                        shifted.add(id(blk))
            print(f"[MVP-ActL2] Shifted inner blocks in {key} by +{outerMax} bytes (inner peak {innerMaxBefore} -> total {outerMax + innerMaxBefore} bytes)")
    return _orig_computeMemoryMap(self, ctxt, tilingSolution)

Tiler.computeMemoryMap = _patched_computeMemoryMap

# =====================================================================
# Patch 3: Fix Deeploy TileConstraint.wrapTilingSolution for mixed L3-in / L2-out
#   When an input lives in L3 while output lives in L2, the L3->L2 loop
#   already iterates over the K L2->L1 output cubes via targetIdx==0->1.
#   Thus for targetMemLevel=="L1", split arrayOfCubes into [[c0],[c1],...,[c_{K-1}]].
# =====================================================================
_orig_wrapTilingSolution = TileConstraint.wrapTilingSolution.__func__
@classmethod
def _patched_wrapTilingSolution(cls, tilingSolution, targetMemLevel, ctxt, operatorRepresentation):
    flatReplacement, tilingSchedules = _orig_wrapTilingSolution(cls, tilingSolution, targetMemLevel, ctxt, operatorRepresentation)
    outVar, outTensorConstraint = next(iter(tilingSolution.outputTensorMemoryConstraints.items()))
    memoryPath = list(outTensorConstraint.memoryConstraints.keys())
    if len(memoryPath) >= 2 and targetMemLevel == memoryPath[1]:
        # Check if any input tensor starts above memoryPath[0] (e.g. L3 when output starts at L2)
        hasHigherInput = False
        for tc in tilingSolution.inputTensorMemoryConstraints.values():
            inPath = list(tc.memoryConstraints.keys())
            if memoryPath[0] in inPath and inPath.index(memoryPath[0]) > 0:
                hasHigherInput = True
                break
        if hasHigherInput and len(tilingSchedules) == 1 and len(tilingSchedules[0].outputLoadSchedule) > 1:
            # Re-split into 1-tile schedules per outer L3->L2 iteration
            orig = tilingSchedules[0]
            n = len(orig.outputLoadSchedule)
            from Deeploy.TilingExtension.TilingCodegen import TilingSchedule
            newSchedules = []
            for i in range(n):
                newSchedules.append(TilingSchedule(
                    inputBaseOffsets=orig.inputBaseOffsets,
                    outputBaseOffsets=orig.outputBaseOffsets,
                    inputLoadSchedule=[orig.inputLoadSchedule[i]],
                    outputLoadSchedule=[orig.outputLoadSchedule[i]],
                ))
            return flatReplacement, newSchedules
    return flatReplacement, tilingSchedules

TileConstraint.wrapTilingSolution = _patched_wrapTilingSolution

# =====================================================================
# Patch 4: Fix stateless closure reference offset in SingleBufferingTilingCodeGeneration
#   Instead of initializing ref = base + 0 and incrementing ref += delta
#   (which resets to +0 on every outer closure call!), compute
#   ref = (void*)((char*)base + offset[TILING_I]) directly inside the loop.
# =====================================================================
_absOffsetLinearTemplate = NodeTemplate("""
// ABS OFFSET UPDATE ${reference}
${reference} = (void*)((char*)(${base}) + (${tileIdxVar}) * ${step});
""")
_absOffsetTableTemplate = NodeTemplate("""
// ABS OFFSET UPDATE ${reference}
${reference} = (void*)((char*)(${base}) + ${absOffset}[${tileIdxVar}]);
""")

def _patched_generateTransferScheduleCalls(self, ctxt, operatorRepresentation, transferSchedule,
                                           tensorMemoryConstraintDict, tileIdxVar, direction):
    callStack = []
    futures = set()
    for tensorName, rectangles in dictOfArrays(transferSchedule).items():
        localBuffer = ctxt.lookup(operatorRepresentation[tensorName])
        assert localBuffer._memoryLevel == self.localMemory
        assert isinstance(localBuffer, _ReferenceBuffer)
        externalBuffer = ctxt.lookup(localBuffer._referenceName)
        assert isinstance(externalBuffer, VariableBuffer)
        tensorMemoryConstraint = tensorMemoryConstraintDict[externalBuffer.name]
        externalBufferShape = tensorMemoryConstraint.memoryConstraints[self.externalMemory].shape
        assert externalBufferShape is not None

        rectangles, externalBufferShape = self._legalizeTransfers(
            rectangles, tuple(externalBufferShape),
            localBuffer._type.referencedType.typeWidth,
            self.isFinalMemoryLevel(tensorMemoryConstraint))

        externalBufferRef = self._hoistReference(ctxt,
                                                 externalBuffer.name + "_ref",
                                                 externalBuffer,
                                                 shape=externalBufferShape,
                                                 override_type=VoidType)

        # Compute exact byte offset for every tile TILING_I
        extStrides = stridesFromShape(externalBufferRef.shape)
        absOffsets = [calculateFlatOffset(rect.offset, extStrides) for rect in rectangles]
        if len(absOffsets) > 0 and any(o != 0 for o in absOffsets):
            if len(absOffsets) >= 2 and absOffsets[0] == 0 and all(absOffsets[i] == i * absOffsets[1] for i in range(len(absOffsets))):
                callStack.append(CodeSnippet(_absOffsetLinearTemplate, {
                    "reference": externalBufferRef.name,
                    "base": externalBuffer.name,
                    "tileIdxVar": tileIdxVar,
                    "step": absOffsets[1],
                }))
            else:
                offBuf = self._hoistValues(ctxt, f"{tensorName}_absOffset", absOffsets)
                callStack.append(CodeSnippet(_absOffsetTableTemplate, {
                    "reference": externalBufferRef.name,
                    "base": externalBuffer.name,
                    "tileIdxVar": tileIdxVar,
                    "absOffset": offBuf.name,
                }))

        future = self.dma.getFuture(tensorName, direction)
        if future not in futures:
            callStack.append(future.alloc())

        callStack.extend(
            self._generateDmaTransferCalls(ctxt, tensorName, rectangles, tileIdxVar, localBuffer,
                                           externalBufferRef, direction, future))
        futures.add(future)

    return ctxt, callStack, futures

SingleBufferingTilingCodeGeneration._generateTransferScheduleCalls = _patched_generateTransferScheduleCalls

# =====================================================================
# Run codegen for 16.84 MB Tests/Models/Transformer
# =====================================================================
import onnx, onnx_graphsurgeon as gs
from testUtils.codeGenerate import generateTestNetwork
from testUtils.typeMapping import inferTypeAndOffset

sys.argv = [
    "testMVP.py",
    "-t", "Tests/Models/Transformer",
    "-d", "TEST_SIRACUSA_W_NEUREKA/Tests/Models/Transformer",
    "-p", "Siracusa_w_neureka",
    "--defaultMemLevel", "L3",
    "--doublebuffer",
    "--l1", "30000",
    "--l2", "1024000",
    "--memAllocStrategy", "TetrisRandom",
    "--searchStrategy", "random-max",
    "--profileTiling",
]

parser = testMVP.TestGeneratorArgumentParser(description="MVP")
parser.add_argument("--debug", action="store_true", default=False)
parser.add_argument("--defaultMemLevel", type=str, default="L2")
parser.add_argument("--neureka-wmem", dest="neureka_wmem", action="store_true", default=False)
parser.add_argument("--enableStrides", action="store_true", default=False)
parser.add_argument("--doublebuffer", action="store_true")
parser.add_argument("--l1", type=int, default=64000)
parser.add_argument("--l2", type=int, default=1024000)
parser.add_argument("--l3", type=int, default=None)
parser.add_argument("--randomizedMemoryScheduler", action="store_true")
parser.add_argument("--profileTiling", action="store_true")
parser.add_argument("--memAllocStrategy", type=str, default="TetrisRandom")
parser.add_argument("--searchStrategy", type=str, default="random-max")
parser.add_argument("--plotMemAlloc", action="store_true")
parser.add_argument("--shouldFail", action="store_true", default=False)
args = parser.parse_args()
args.cores = 8

verbosityCfg = CodeGenVerbosity()
verbosityCfg.tilingProfiling = args.profileTiling

onnx_graph = onnx.load_model(f"{args.dir}/network.onnx")
graph = gs.import_onnx(onnx_graph)
inputs = np.load(f"{args.dir}/inputs.npz")
outputs = np.load(f"{args.dir}/outputs.npz")
test_input_original_dtypes = [inputs[x].dtype for x in inputs.files]
test_inputs = [inputs[x].reshape(-1).astype(np.float64) for x in inputs.files]
test_outputs = [outputs[x].reshape(-1).astype(np.float64) for x in outputs.files]

L3 = MemoryLevel(name="L3", neighbourNames=["L2"], size=64000000)
L2 = MemoryLevel(name="L2", neighbourNames=["L3", "L1"], size=args.l2)
L1 = MemoryLevel(name="L1", neighbourNames=["L2"], size=args.l1)
memoryHierarchy = MemoryHierarchy([L3, L2, L1])
memoryHierarchy.setDefaultMemoryLevel("L3")

deployer, signProp = testMVP.setupDeployer(graph, memoryHierarchy, L1, L2, verbosityCfg, args)
inputTypes, inputOffsets = {}, {}
for idx, num in enumerate(test_inputs):
    dt = test_input_original_dtypes[idx]
    t, off = inferTypeAndOffset(num, signProp, original_dtype=dt)
    inputTypes[f"input_{idx}"] = t
    inputOffsets[f"input_{idx}"] = off

_ = deployer.prepare(verbosityCfg)
if signProp:
    test_inputs = [val - inputOffsets[f"input_{i}"] for i, val in enumerate(test_inputs)]
    for i, vals in enumerate(test_outputs):
        buf = deployer.ctxt.lookup(f"output_{i}")
        if buf._type.referencedType.typeName != "float32_t" and not buf._signed:
            vals -= buf.nLevels // 2

generateTestNetwork(deployer, test_inputs, test_outputs, args.dumpdir, verbosityCfg)
print("[MVP-ActL2] CODEGEN SUCCEEDED!")
