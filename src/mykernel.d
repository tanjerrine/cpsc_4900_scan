@compute(CompileFor.deviceOnly) module mykernels;
pragma(LDC_no_moduleinfo);

import ldc.dcompute;
import dcompute.std.index;
import dcompute.std.memory;
import dcompute.std.sync;
import dcompute.std.atomic;
import sharedconfig;
//pragma(LDC_intrinsic, "llvm.nvvm.barrier0")
//void barrier();
//pragma(LDC_intrinsic, "llvm.nvvm.atomic.load.add.f32.p1f32")
//float atomicAddG(GlobalPointer!float ptr, float val);

//enum SEGMENT_LENGTH = 8;
enum UNGUARDED = false;
//enum BLOCK_THREADS = 1024;a

T addOp(T)(T a, T b) pure nothrow @safe @nogc {
	return a + b;
}

T guardedReduce(size_t ITERATION, alias scanOp, T)(GlobalPointer!T rakingPtr, T partial, size_t linearTid, size_t offset) {
    static if (ITERATION < SEGMENT_LENGTH) { //static foreach
        if (UNGUARDED || ((linearTid * SEGMENT_LENGTH + ITERATION) < BLOCK_THREADS))
            partial = scanOp(partial, rakingPtr[ITERATION + offset]);
        return guardedReduce!(ITERATION + 1, scanOp, T)(rakingPtr, partial, linearTid, offset);
    } else {
        return partial;
    }
}

T guardedReduce(alias scanOp, T, int SEGMENT_LENGTH, int BLOCK_THREADS)(GlobalPointer!T rakingPtr, GlobalPointer!T outPtr, T partial, size_t linearTid, size_t offset) {
	static foreach (i; 0 .. SEGMENT_LENGTH) {
        if (UNGUARDED || ((linearTid * SEGMENT_LENGTH + i) < BLOCK_THREADS)) {
			partial = scanOp(partial, rakingPtr[i + offset]);
			outPtr[i + offset] = partial;
		}
	}
	return partial;
}

void doBlockScan(alias scanOp, T, int SEGMENT_LENGTH, int N)(GlobalPointer!T in_, GlobalPointer!T out_, SharedPointer!T locals) {
	auto id = SharedIndex.x;
	locals[id] = guardedReduce!(scanOp, T, SEGMENT_LENGTH, N)(in_, out_, 0.0f, id, id * SEGMENT_LENGTH);	
	barrier();
	if (id == 0) {
		for (int i = 1; i < SharedDimension.x; i++) {
			locals[i] = scanOp(locals[i-1], locals[i]);
		}
	}
	barrier();
	if (id > 0) {
		static foreach (i; 0 .. SEGMENT_LENGTH) {
			if (UNGUARDED || ((id * SEGMENT_LENGTH + i) < N))
				out_[id * SEGMENT_LENGTH + i] = scanOp(locals[id - 1], out_[id * SEGMENT_LENGTH + i]);
		}
	}
}

@kernel void testAtomicAdd(T)(GlobalPointer!T in_)
{
	alias SB = SharedBlock!(float, 128);

	SharedPointer!int locals = SharedPointer!int.init;
	locals[0] = 0;
	atomicAddShared!int(locals, 1);
	in_[0] = locals[0];
}

void set_local_prefix(T)(SharedPointer!(descriptor!T) sts, size_t i, T local) {
	//SharedPointer!(descriptor!T) prefixes_raw = cast(SharedPointer!(descriptor!T)) &sts[0].prefixes[0];
	if (i == 0) {
		sts[i].local = local;
		sts[i].complete = local;
		atomicExchangeShared!(MemoryOrder.release)(cast(ulong) &sts[i].state, COMPLETE);
	} 
	else {
		sts[i].local = local;
		atomicExchangeShared!(MemoryOrder.release)(cast(ulong) &sts[i].state, LOCAL);
	} 
	// no such thing as notify_all ... 
}

T wait_for_predecessor_prefix(alias scanOp, T)(SharedPointer!(descriptor!T) sts, size_t i) {
	T predecessor_prefix = T(0);
	//descriptor!T* prefixes_raw = &sts.prefixes[0];
	for (int p = cast(int)i - 1; p >= 0; --p) {
		while (atomicAddShared!(MemoryOrder.acquire)(cast(SharedPointer!int) &sts[p].state, 0) == UNAVAILABLE) {
			;
		}
		int state = atomicAddShared!(MemoryOrder.acquire)(cast(SharedPointer!int) &sts[p].state, 0);
		if (state == LOCAL) {
			predecessor_prefix = scanOp(sts[p].local, predecessor_prefix);
		} else if (state == COMPLETE) {
			predecessor_prefix = scanOp(sts[p].complete,  predecessor_prefix);
			break;
		}
	}
	sts[i].complete = scanOp(predecessor_prefix, sts[i].local);
	atomicExchangeShared!(MemoryOrder.release)(cast(ulong) &sts[i].state, COMPLETE);
	
	return predecessor_prefix;
}

void set_local_prefix(T)(GlobalPointer!(descriptor!T) sts, size_t i, T local) {
	//SharedPointer!(descriptor!T) prefixes_raw = cast(SharedPointer!(descriptor!T)) &sts[0].prefixes[0];
	if (i == 0) {
		sts[i].local = local;
		sts[i].complete = local;
		atomicExchange!(MemoryOrder.release)(cast(GlobalPointer!(int)) &sts[i].state, COMPLETE);
	} 
	else {
		sts[i].local = local;
		atomicExchange!(MemoryOrder.release)(cast(GlobalPointer!(int)) &sts[i].state, LOCAL);
	} 
	// no such thing as notify_all ... 
}

T wait_for_predecessor_prefix(alias scanOp, T)(GlobalPointer!(descriptor!T) sts, size_t i) {
	T predecessor_prefix = T(0);
	//descriptor!T* prefixes_raw = &sts.prefixes[0];
	for (int p = cast(int)i - 1; p >= 0; --p) {
		while (atomicAdd!(MemoryOrder.acquire)(cast(GlobalPointer!int) &sts[p].state, 0) == UNAVAILABLE) {
			;
		}
		int state = atomicAdd!(MemoryOrder.acquire)(cast(GlobalPointer!int) &sts[p].state, 0);
		if (state == LOCAL) {
			predecessor_prefix = scanOp(sts[p].local, predecessor_prefix);
		} else if (state == COMPLETE) {
			predecessor_prefix = scanOp(sts[p].complete,  predecessor_prefix);
			break;
		}
	}
	sts[i].complete = scanOp(predecessor_prefix, sts[i].local);
	atomicExchange!(MemoryOrder.release)(cast(GlobalPointer!int) &sts[i].state, COMPLETE);
	
	return predecessor_prefix;
}

@kernel void deviceScan(alias scanOp, T, int in_threads_per_block, int num_blocks, int N)(GlobalPointer!T in_, GlobalPointer!T out_, GlobalPointer!(SharedBlockDec!(T, num_blocks)) gb) {
	enum int tile_size = (N + num_blocks - 1) / num_blocks;
	enum int threads_per_block = tile_size < in_threads_per_block ? tile_size : in_threads_per_block;
	enum int SEGMENT_LENGTH = (tile_size + threads_per_block - 1) / threads_per_block;
	// each block's shared memory should have #locals = #threads for block scan
	// tile_size may be larger than #threads
	alias SBD = SharedBlockDevice!(T, in_threads_per_block);
	SharedPointer!SBD shared_b = SharedPointer!SBD.init;
	SharedPointer!T locals = SharedPointer!T.init;
	SharedPointer!int gt_state_ptr = cast(SharedPointer!int) &shared_b.state;

	GlobalPointer!(descriptor!T) sts = cast(GlobalPointer!(descriptor!T)) &gb[0].sts[0];

	int tile = cast(int)GroupIndex.x;
	// all threads must call cooperative function
	doBlockScan!(scanOp, T, SEGMENT_LENGTH, tile_size)(cast(GlobalPointer!T)(in_ + tile * tile_size), cast(GlobalPointer!T)(out_ + tile * tile_size), locals);
	if (SharedIndex.x == 0) {
		set_local_prefix!T(sts, tile, locals[SharedDimension.x - 1]); // SharedDimension may be less than tile_size enum
		if (tile != 0) {
			T pred = wait_for_predecessor_prefix!(scanOp, T)(sts, tile);	
//			// use first thread to to shared block prefix to other threads
			shared_b.block_pred = pred;
			// signal pred is ready
			atomicExchangeShared!(MemoryOrder.release)(cast(ulong) gt_state_ptr, COMPLETE);
			static foreach(i; 0 .. SEGMENT_LENGTH) {
				if (UNGUARDED || ((GlobalIndex.x * SEGMENT_LENGTH + i) < N))
					out_[GlobalIndex.x * SEGMENT_LENGTH + i] = scanOp(pred, out_[GlobalIndex.x * SEGMENT_LENGTH + i]);
			}
		}
		else {
			atomicExchangeShared!(MemoryOrder.release)(cast(ulong) gt_state_ptr, COMPLETE);
		}
			
	}
	if (SharedIndex.x != 0) {
		// other threads also help copy
		while (atomicAddShared!(MemoryOrder.acquire)(gt_state_ptr, 0) == UNAVAILABLE) {
			;
		}
		T pred = shared_b.block_pred;
		static foreach(i; 0 .. SEGMENT_LENGTH) {
			if (UNGUARDED || ((GlobalIndex.x * SEGMENT_LENGTH + i) < N))
				out_[GlobalIndex.x * SEGMENT_LENGTH + i] = scanOp(pred, out_[GlobalIndex.x * SEGMENT_LENGTH + i]);
		}
	}
}

@kernel void decoupledBlockScan(alias scanOp, T, int block_size, int N)(GlobalPointer!T in_, GlobalPointer!T out_)
{
	enum int SEGMENT_LENGTH = (N + block_size - 1) / block_size;
	// shared memory allocated during kernel launch  
	alias SB = SharedBlockDec!(float, block_size);

	SharedPointer!SB sb = SharedPointer!SB.init;
	SharedPointer!int counter = cast(SharedPointer!int) &sb.counter;
	SharedPointer!(descriptor!T) sts = SharedPointer!(descriptor!T).init;

	counter[0] = 0;

	int tile = atomicAddShared!(MemoryOrder.release)(counter, 1);
	set_local_prefix!(T)(cast(SharedPointer!(descriptor!T))sts, tile, guardedReduce!(scanOp, T, SEGMENT_LENGTH, N)(in_, out_, 0.0f, tile, tile * SEGMENT_LENGTH));

	if (tile != 0) {
		T pred = wait_for_predecessor_prefix!(scanOp, T)(sts, tile);	
		static foreach(i; 0 .. SEGMENT_LENGTH) {
			if (UNGUARDED || ((tile * SEGMENT_LENGTH + i) < N))
				out_[tile * SEGMENT_LENGTH + i] = scanOp(pred, out_[tile * SEGMENT_LENGTH + i]);
		}
	}
}


@kernel void naiveBlockScan(alias scanOp, T, int block_size, int N)(GlobalPointer!T in_, GlobalPointer!T out_)
{
	enum int SEGMENT_LENGTH = (N + block_size - 1) / block_size;
	// shared memory allocated during kernel launch  
	SharedPointer!T locals = SharedPointer!T.init;

	doBlockScan!(scanOp, T, SEGMENT_LENGTH, N)(in_, out_, locals);
}

@kernel void serialScan(alias scanOp, T, int N)(GlobalPointer!T in_, GlobalPointer!T out_) 
{
	out_[0] = in_[0];
	static foreach(i; 1 .. N) {
		out_[i] = scanOp(out_[i-1], in_[i]);
	}
}
@kernel void saxpy(GlobalPointer!(float) res,
                   float alpha,GlobalPointer!(float) x,
                   GlobalPointer!(float) y, 
                   size_t N)
{
    auto i = GlobalIndex.x;
    if (i >= N) return;
    res[i] = alpha*x[i] + y[i];
}

alias gf = GlobalPointer!float;
@kernel void mykernel(gf a, gf b, float c)
{
	auto i = GlobalIndex.x;
	a[i] = b[i] + c;
}

alias aagf = AutoIndexed!(GlobalPointer!(float));

@kernel void auto_index_test(aagf a,
                             aagf b,
                             aagf c)
{
    a = b + c;
}
