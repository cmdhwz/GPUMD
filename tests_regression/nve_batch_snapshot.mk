# Include after src/makefile; this target is opt-in and uses its GPUMD objects.
.PHONY: nve_batch_snapshot
nve_batch_snapshot: ../tests_regression/nve_batch_snapshot.cu $(filter-out main_gpumd/main.o,$(OBJ_GPUMD))
	$(CC) $(CFLAGS) $(INC) $^ -o ../tests_regression/nve_batch_snapshot $(LDFLAGS) $(LIBS)
