#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

typedef unsigned char  u8;
typedef unsigned int   u32;

#define OP_GEMM    1
#define OP_RELU    2
#define OP_SOFTMAX 3

#define DTYPE_F32  1
#define U32_NONE   0xFFFFFFFFu

struct Tensor {
    const char *name;
    u8 dtype;
    u8 rank;
    u32 d0, d1;
    u8 is_init;
    u32 data_off;
    u32 data_bytes;
    float *data;
};

struct Node {
    u8 op;
    u8 n_in;
    u8 n_out;
    u32 in0, in1, in2;
    u32 out0;
    float alpha;
    float beta;
    u8 transA;
    u8 transB;
    u8 axis;
};

struct Model {
    u32 num_tensors;
    u32 num_nodes;
    u32 num_inputs;
    u32 num_outputs;

    u32 *input_ids;
    u32 *output_ids;

    struct Tensor *tensors;
    struct Node *nodes;

    u8 *str_blob;
    u32 str_size;

    u8 *weights_blob;
    u32 weights_size;

    float *arena;
    u32 arena_floats;
};

static u32 rd_u32(const u8 **p) {
    const u8 *s = *p;
    u32 v = (u32)s[0] | ((u32)s[1] << 8) | ((u32)s[2] << 16) | ((u32)s[3] << 24);
    *p += 4;
    return v;
}

static float rd_f32(const u8 **p) {
    u32 u = rd_u32(p);
    union { 
        u32 u;
        float f;
    } x;
    x.u = u;
    return x.f;
}

static u8 rd_u8(const u8 **p) {
    u8 v = **p;
    *p += 1;
    return v;
}

static u8* load_file(const char *path, u32 *out_size) {
    FILE *f = fopen(path, "rb");
    long n;
    u8 *buf;
    size_t got;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf = (u8*)malloc((size_t)n);
    got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    *out_size = (u32)n;
    return buf;
}

static u32 tensor_elems(const struct Tensor *t) {
    u32 a = (t->rank >= 1) ? t->d0 : 1;
    u32 b = (t->rank >= 2) ? t->d1 : 1;
    return a * b;
}

static int gemm2d(const float *A, u32 a0, u32 a1, int transA,
                  const float *B, u32 b0, u32 b1, int transB,
                  const float *C, u32 c0, u32 c1,
                  float alpha, float beta,
                  float *Y, u32 y0, u32 y1)
{
    u32 M, K, N, kB;
    u32 m, n, k;

    M = transA ? a1 : a0;
    K = transA ? a0 : a1;
    kB = transB ? b1 : b0;
    N  = transB ? b0 : b1;

    for (m = 0; m < M; ++m) {
        for (n = 0; n < N; ++n) {
            double acc = 0.0;
            for (k = 0; k < K; ++k) {
                float av, bv;
                if (!transA) {
                    av = A[m * a1 + k];
                }else {
                    av = A[k * a1 + m];
                }
                if (!transB) {
                    bv = B[k * b1 + n];
                }else {
                    bv = B[n * b1 + k];
                }
                acc += (double)av * (double)bv;
            }
            if (C) {
                float cv = 0.0f;
                if (c0 == 0 || c1 == 0) {
                    cv = 0.0f;
                } else if ((c0 == 1 && c1 == N) || (c0 == N && c1 == 1)) {
                    cv = C[n];
                } else if (c0 == M && c1 == N) {
                    cv = C[m * c1 + n];
                } else if (c0 == 1 && c1 == 1) {
                    cv = C[0];
                } else {
                    return 0;
                }
                Y[m * y1 + n] = (float)(alpha * acc + beta * (double)cv);
            } else {
                Y[m * y1 + n] = (float)(alpha * acc);
            }
        }
    }
    return 1;
}

static void relu(float *x, u32 n) {
    u32 i;
    for (i = 0; i < n; ++i) {
        if (x[i] < 0.0f) x[i] = 0.0f;
    }
}

static int softmax(const float *x, u32 rows, u32 cols, float *y) {
    u32 r, c;
    for (r = 0; r < rows; ++r) {
        double maxv = -1e300;
        double sum = 0.0;
        for (c = 0; c < cols; ++c) {
            double v = (double)x[r * cols + c];
            if (v > maxv) maxv = v;
        }
        for (c = 0; c < cols; ++c) {
            double e = exp((double)x[r * cols + c] - maxv);
            y[r * cols + c] = (float)e;
            sum += e;
        }
        if (sum == 0.0) return 0;
        for (c = 0; c < cols; ++c) {
            y[r * cols + c] = (float)((double)y[r * cols + c] / sum);
        }
    }
    return 1;
}

static void model_free(struct Model *m) {
    if (!m) return;
    free(m->input_ids);
    free(m->output_ids);
    free(m->tensors);
    free(m->nodes);
    free(m->str_blob);
    free(m->weights_blob);
    free(m->arena);
    free(m);
}

static struct Model* model_load(const char *path) {
    u32 size = 0;
    u8 *file = load_file(path, &size);
    const u8 *p;
    struct Model *m;
    u32 i;

    if (!file) return NULL;
    p = file;

    if (size < 4) { free(file); return NULL; }
    if (!(p[0]=='M' && p[1]=='P' && p[2]=='K' && p[3]=='1')) { free(file); return NULL; }
    p += 4;

    m = (struct Model*)calloc(1, sizeof(*m));

    (void)rd_u32(&p);
    m->num_tensors = rd_u32(&p);
    m->num_nodes = rd_u32(&p);
    m->num_inputs = rd_u32(&p);
    m->num_outputs = rd_u32(&p);
    m->str_size = rd_u32(&p);
    m->weights_size = rd_u32(&p);

    m->input_ids = (u32*)malloc(sizeof(u32) * m->num_inputs);
    m->output_ids = (u32*)malloc(sizeof(u32) * m->num_outputs);
    m->tensors = (struct Tensor*)calloc(m->num_tensors, sizeof(struct Tensor));
    m->nodes = (struct Node*)calloc(m->num_nodes, sizeof(struct Node));

    for (i = 0; i < m->num_inputs; ++i) m->input_ids[i] = rd_u32(&p);
    for (i = 0; i < m->num_outputs; ++i) m->output_ids[i] = rd_u32(&p);

    for (i = 0; i < m->num_tensors; ++i) {
        u32 name_off = rd_u32(&p);
        u8 dtype = rd_u8(&p);
        u8 rank = rd_u8(&p);
        (void)rd_u8(&p); (void)rd_u8(&p);
        u32 d0 = rd_u32(&p);
        u32 d1 = rd_u32(&p);
        u32 data_off = rd_u32(&p);
        u32 data_bytes = rd_u32(&p);
        u8 is_init = rd_u8(&p);
        (void)rd_u8(&p);
        (void)rd_u8(&p);
        (void)rd_u8(&p);

        m->tensors[i].name = (const char*)(0);
        m->tensors[i].dtype = dtype;
        m->tensors[i].rank = rank;
        m->tensors[i].d0 = d0;
        m->tensors[i].d1 = d1;
        m->tensors[i].is_init = is_init;
        m->tensors[i].data_off = data_off;
        m->tensors[i].data_bytes = data_bytes;
        (void)name_off;
    }

    for (i = 0; i < m->num_nodes; ++i) {
        struct Node *nd = &m->nodes[i];
        nd->op = rd_u8(&p);
        nd->n_in = rd_u8(&p);
        nd->n_out= rd_u8(&p);
        (void)rd_u8(&p);
        nd->in0 = rd_u32(&p);
        nd->in1 = rd_u32(&p);
        nd->in2 = rd_u32(&p);
        nd->out0 = rd_u32(&p);
        nd->alpha = rd_f32(&p);
        nd->beta = rd_f32(&p);
        nd->transA = rd_u8(&p);
        nd->transB = rd_u8(&p);
        nd->axis = rd_u8(&p);
        (void)rd_u8(&p);
    }

    m->str_blob = (u8*)malloc(m->str_size);
    memcpy(m->str_blob, p, m->str_size);
    p += m->str_size;

    m->weights_blob = (u8*)malloc(m->weights_size);
    memcpy(m->weights_blob, p, m->weights_size);
    p += m->weights_size;

    free(file);

    m->arena_floats = 0;
    for (i = 0; i < m->num_tensors; ++i) {
        struct Tensor *t = &m->tensors[i];
        if (t->is_init) {
            if (t->data_off + t->data_bytes > m->weights_size) { model_free(m); return NULL; }
            t->data = (float*)(m->weights_blob + t->data_off);
        } else {
            u32 n = tensor_elems(t);
            m->arena_floats += n;
        }
    }

    m->arena = (float*)malloc(sizeof(float) * m->arena_floats);
    {
        u32 off = 0;
        for (i = 0; i < m->num_tensors; ++i) {
            struct Tensor *t = &m->tensors[i];
            if (!t->is_init) {
                u32 n = tensor_elems(t);
                t->data = m->arena + off;
                off += n;
            }
        }
    }

    return m;
}

static int model_run(struct Model *m, const float *input, u32 batch) {
    u32 i;
    u32 in_id, out_id;
    struct Tensor *tin;
    (void)out_id;

    in_id = m->input_ids[0];
    out_id = m->output_ids[0];
    tin = &m->tensors[in_id];


    tin->d0 = batch;
    memcpy(tin->data, input, sizeof(float) * batch * tin->d1);

    for (i = 0; i < m->num_nodes; ++i) {
        struct Node *nd = &m->nodes[i];
        if (nd->op == OP_GEMM) {
            struct Tensor *A = &m->tensors[nd->in0];
            struct Tensor *B = &m->tensors[nd->in1];
            struct Tensor *C = (nd->in2 != U32_NONE) ? &m->tensors[nd->in2] : (struct Tensor*)0;
            struct Tensor *Y = &m->tensors[nd->out0];

            {
                u32 a0 = A->d0, a1 = A->d1;
                u32 b0 = B->d0, b1 = B->d1;
                u32 M = nd->transA ? a1 : a0;
                u32 N = nd->transB ? b0 : b1;
                Y->rank = 2;
                Y->d0 = M;
                Y->d1 = N;
            }

            if (!gemm2d(A->data, A->d0, A->d1, nd->transA,
                       B->data, B->d0, B->d1, nd->transB,
                       C ? C->data : (const float*)0,
                       C ? C->d0 : 0, C ? C->d1 : 0,
                       nd->alpha, nd->beta,
                       Y->data, Y->d0, Y->d1))
                return 0;

        } else if (nd->op == OP_RELU) {
            struct Tensor *X = &m->tensors[nd->in0];
            struct Tensor *Y = &m->tensors[nd->out0];
            u32 n = tensor_elems(X);
            memcpy(Y->data, X->data, sizeof(float) * n);
            Y->rank = X->rank; Y->d0 = X->d0; Y->d1 = X->d1;
            relu(Y->data, n);

        } else if (nd->op == OP_SOFTMAX) {
            struct Tensor *X = &m->tensors[nd->in0];
            struct Tensor *Y = &m->tensors[nd->out0];
            if (nd->axis != 1) return 0;
            Y->rank = 2; Y->d0 = X->d0; Y->d1 = X->d1;
            if (!softmax(X->data, X->d0, X->d1, Y->data)) return 0;

        } else {
            return 0;
        }
    }
    return 1;
}

int main(int argc, char **argv) {
    struct Model *m;
    u32 batch = 1;
    u32 K;
    float *inp;
    u32 i, j;
    clock_t t0, t1;

    if (argc < 2) {
        printf("Usage: %s model.mpk [batch]\n", argv[0]);
        return 1;
    }
    if (argc >= 3) batch = (u32)atoi(argv[2]);

    m = model_load(argv[1]);
    if (!m) {
        printf("Failed to load model\n");
        return 1;
    }

    {
        struct Tensor *tin = &m->tensors[m->input_ids[0]];
        K = tin->d1;
    }

    inp = (float*)malloc(sizeof(float) * batch * K);

    for (i = 0; i < batch; ++i) {
        for (j = 0; j < K; ++j) {
            inp[i*K + j] = (float)(0.01 * (double)(i + j));
        }
    }

    t0 = clock();
    if (!model_run(m, inp, batch)) {
        printf("Run failed\n");
        free(inp);
        model_free(m);
        return 1;
    }
    t1 = clock();

    {
        struct Tensor *tout = &m->tensors[m->output_ids[0]];
        u32 rows = tout->d0, cols = tout->d1;
        printf("Output shape: %u x %u\n", rows, cols);
        for (i = 0; i < rows; ++i) {
            printf("y[%u]:", i);
            for (j = 0; j < cols; ++j) {
                printf(" %.6f", tout->data[i*cols + j]);
            }
            printf("\n");
        }
    }

    printf("Time: %.3f ms\n", 1000.0 * (double)(t1 - t0) / (double)CLOCKS_PER_SEC);

    free(inp);
    model_free(m);
    return 0;
}
