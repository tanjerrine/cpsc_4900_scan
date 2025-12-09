@compute(CompileFor.hostAndDevice) module sharedconfig;

import ldc.dcompute;
//import dcompute.std.atomic;

enum {
	UNAVAILABLE = 0,
	LOCAL = 1,
	COMPLETE = 2
}

struct descriptor(T) {
	T local = T.init;
	T complete = T.init;
	int state = UNAVAILABLE;
};

struct SharedBlockDec(T, size_t NUM_TILES) 
{
	descriptor!T[NUM_TILES] sts;
	int counter;
}

struct SharedBlock(T, size_t NUM_PARTIALS)
{
	T[NUM_PARTIALS] partials;
}

struct SharedBlockDevice(T, size_t NUM_LOCALS)
{
	T[NUM_LOCALS] locals;
	int state = UNAVAILABLE;
	T block_pred = T(0);
}
