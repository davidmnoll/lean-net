import ComboExp

def main (args : List String) : IO Unit := do
  if args.contains "--occlusion" then
    ComboExp.runOcclusionMitigationLab
  else if args.contains "--benchmarks" then
    ComboExp.Benchmarks.runVisionDataset "Fashion-MNIST" "data/fashion" 30
    ComboExp.Benchmarks.runVisionDataset "KMNIST (Kuzushiji-MNIST)" "data/kmnist" 40
    ComboExp.Benchmarks.runUnseenSpeakerFSDD "data/fsdd/free-spoken-digit-dataset-master/recordings"
  else
    ComboExp.runComboBenchmark
