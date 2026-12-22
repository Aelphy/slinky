#include <gtest/gtest.h>

#include <initializer_list>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "slinky/base/ref_count.h"
#include "slinky/builder/pipeline.h"
#include "slinky/builder/test/context.h"
#include "slinky/builder/test/funcs.h"
#include "slinky/builder/test/util.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/pipeline.h"
#include "slinky/runtime/stmt.h"

namespace slinky {

// This set of tests ensures that we don't alias buffers when doing so would violate assumptions that the client code
// asked slinky to maintain.

class may_alias : public testing::TestWithParam<bool> {};

INSTANTIATE_TEST_SUITE_P(constrain, may_alias, testing::Bool());

TEST_P(may_alias, transpose_input) {
  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(int));

  auto in_t = buffer_expr::make(ctx, "in_t", 2, sizeof(int));

  const bool may_alias = GetParam();

  if (!may_alias) {
    // Our callback requires the stride to be 1 element.
    in_t->dim(0).stride = sizeof(int);
  }

  // If we want to alias intermediate buffer to the output buffer,
  // we need to tell aliaser that output is unfolded and it's safe to alias.
  in->dim(0).fold_factor = dim::unfolded;
  in->dim(1).fold_factor = dim::unfolded;

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  func transposed = func::make_copy({in, {point(y), point(x)}}, {in_t, {x, y}}, eval_ctx.copy);
  func add1 = func::make(
      [=](const buffer<const int>& a, const buffer<int>& b) -> index_t {
        if (!may_alias && a.dim(0).stride() != 4) return 1;
        return add_1<int>(a, b);
      },
      {{{in_t, {point(x), point(y)}}}}, {{{out, {x, y}}}}, call_stmt::attributes{.name = "add1"});

  pipeline p = build_pipeline(ctx, {in}, {out});

  // Run the pipeline.
  const int W = 20;
  const int H = 10;
  buffer<int, 2> in_buf({H, W});
  init_random(in_buf);

  buffer<int, 2> out_buf({W, H});
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx));

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(out_buf(x, y), in_buf(y, x) + 1);
    }
  }

  ASSERT_EQ(eval_ctx.heap.allocs.size(), may_alias ? 0 : 1);
}

TEST_P(may_alias, transpose_output) {
  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(int));

  auto out_t = buffer_expr::make(ctx, "out_t", 2, sizeof(int));

  const bool may_alias = GetParam();

  if (!may_alias) {
    // Our callback requires the stride to be 1 element.
    out_t->dim(0).stride = sizeof(int);
  }

  // If we want to alias intermediate buffer to the output buffer,
  // we need to tell aliaser that output is unfolded and it's safe to alias.
  out->dim(0).fold_factor = dim::unfolded;
  out->dim(1).fold_factor = dim::unfolded;

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  func add1 = func::make(
      [=](const buffer<const int>& a, const buffer<int>& b) -> index_t {
        if (!may_alias && b.dim(0).stride() != 4) return 1;
        return add_1<int>(a, b);
      },
      {{{in, {point(x), point(y)}}}}, {{{out_t, {x, y}}}}, call_stmt::attributes{.name = "add1"});
  func transposed = func::make_copy({out_t, {point(y), point(x)}}, {out, {x, y}}, eval_ctx.copy);

  pipeline p = build_pipeline(ctx, {in}, {out});

  // Run the pipeline.
  const int W = 20;
  const int H = 10;
  buffer<int, 2> in_buf({H, W});
  init_random(in_buf);

  buffer<int, 2> out_buf({W, H});
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx));

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(out_buf(x, y), in_buf(y, x) + 1);
    }
  }

  ASSERT_EQ(eval_ctx.heap.allocs.size(), may_alias ? 0 : 1);
}

TEST_P(may_alias, aligned) {
  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(short));

  auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(short));

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  intm->dim(0).bounds = align(intm->dim(0).bounds, 2);

  // In this pipeline, the result is copied to two outputs. We can only alias in this case if we know the two outputs
  // have the same bounds.
  const bool may_alias = GetParam();
  if (may_alias) {
    out->dim(0).bounds = align(out->dim(0).bounds, 2);
  }

  // If we want to alias intermediate buffer to the output buffer,
  // we need to tell aliaser that output is unfolded and it's safe to alias.
  out->dim(0).fold_factor = dim::unfolded;
  out->dim(1).fold_factor = dim::unfolded;

  func add = func::make(add_1<short>, {{in, {point(x), point(y)}}}, {{intm, {x, y}}});
  func copied = func::make_copy({intm, {point(x), point(y)}}, {out, {x, y}}, eval_ctx.copy);

  pipeline p = build_pipeline(ctx, {in}, {out});

  // Run the pipeline.
  const int W = 20;
  const int H = 10;
  buffer<short, 2> in_buf({W, H});
  init_random(in_buf);

  buffer<short, 2> out_buf({W, H});
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(out_buf(x, y), in_buf(x, y) + 1);
    }
  }

  ASSERT_EQ(eval_ctx.heap.allocs.size(), may_alias ? 0 : 1);
  ASSERT_EQ(eval_ctx.copy_calls, may_alias ? 0 : 1);
}

TEST_P(may_alias, same_bounds) {
  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(short));
  auto out1 = buffer_expr::make(ctx, "out1", 2, sizeof(short));
  auto out2 = buffer_expr::make(ctx, "out2", 2, sizeof(short));

  auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(short));

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  // In this pipeline, the result is copied to two outputs. We can only alias in this case if we know the two outputs
  // have the same bounds.
  const bool may_alias = GetParam();
  if (may_alias) {
    out2->dim(0).bounds = out1->dim(0).bounds;
    out2->dim(1).bounds = out1->dim(1).bounds;
  }

  // If we want to alias intermediate buffer to the output buffer,
  // we need to tell aliaser that output is unfolded and it's safe to alias.
  out1->dim(0).fold_factor = dim::unfolded;
  out1->dim(1).fold_factor = dim::unfolded;
  out2->dim(0).fold_factor = dim::unfolded;
  out2->dim(1).fold_factor = dim::unfolded;

  func add = func::make(add_1<short>, {{in, {point(x), point(y)}}}, {{intm, {x, y}}});
  func copied1 = func::make_copy({intm, {point(x), point(y)}}, {out1, {x, y}}, eval_ctx.copy);
  func copied2 = func::make_copy({intm, {point(x), point(y)}}, {out2, {x, y}}, eval_ctx.copy);

  pipeline p = build_pipeline(ctx, {in}, {out1, out2});

  // Run the pipeline.
  const int W = 20;
  const int H = 10;
  buffer<short, 2> in_buf({W, H});
  init_random(in_buf);

  buffer<short, 2> out1_buf({W, H});
  buffer<short, 2> out2_buf({W, H});
  out1_buf.allocate();
  out2_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out1_buf, &out2_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(out1_buf(x, y), in_buf(x, y) + 1);
      ASSERT_EQ(out2_buf(x, y), in_buf(x, y) + 1);
    }
  }

  // TODO: This requires the buffer_aliaser mutator to learn from checks to prove some predicates it needs to be true.
  // ASSERT_EQ(eval_ctx.heap.allocs.size(), may_alias ? 0 : 1);
  // ASSERT_EQ(eval_ctx.copy_calls, may_alias ? 0 : 2);
}

TEST_P(may_alias, unfolded) {
  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(short));

  auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(short));

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  // In this pipeline, the result is copied to the output, and we want to fold the intermediate buffer and alias it to
  // the output. We can only alias it if we know the output is unfolded.
  const bool may_alias = GetParam();
  if (may_alias) {
    out->dim(1).fold_factor = dim::unfolded;
  }

  // If we want to alias intermediate buffer to the output buffer,
  // we need to tell aliaser that output is unfolded and it's safe to alias.
  out->dim(0).fold_factor = dim::unfolded;

  func add = func::make(add_1<short>, {{in, {point(x), point(y)}}}, {{intm, {x, y}}});
  func copied = func::make_copy({intm, {point(x), point(y)}}, {out, {x, y}}, eval_ctx.copy);

  // The fold factor must be > 1, so we can't assume that the intermediate fold factor divides the output fold factor.
  copied.loops({{y, 2}});

  pipeline p = build_pipeline(ctx, {in}, {out});

  // Run the pipeline.
  const int W = 20;
  const int H = 10;
  buffer<short, 2> in_buf({W, H});
  init_random(in_buf);

  buffer<short, 2> out_buf({W, H});
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(out_buf(x, y), in_buf(x, y) + 1);
    }
  }

  ASSERT_EQ(eval_ctx.heap.allocs.size(), may_alias ? 0 : 1);
}

TEST_P(may_alias, inside_loop) {
  const bool may_alias = GetParam();

  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 1, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 1, sizeof(int));
  auto intm = buffer_expr::make(ctx, "intm", 1, sizeof(int));
  auto intm2 = buffer_expr::make(ctx, "intm2", 1, sizeof(int));

  var x(ctx, "x");

  func mul = func::make(
      multiply_2<int>, {{in, {point(x)}}}, {{intm, {x}}}, call_stmt::attributes{.allow_in_place = 0x1, .name = "mul"});
  func mul2 = func::make(multiply_2<int>, {{intm, {point(x)}}}, {{intm2, {x}}},
      call_stmt::attributes{.allow_in_place = 0x1, .name = "mul2"});
  func add = func::make(
      add_1<int>, {{intm2, {point(x)}}}, {{out, {x}}}, call_stmt::attributes{.allow_in_place = 0x1, .name = "add"});

  add.loops({{x, 1, 1}});

  if (may_alias) {
    intm->store_at({&add, x});
    intm2->store_at({&add, x});
  }

  pipeline p = build_pipeline(ctx, {in}, {out});

  // Run the pipeline
  const int N = 10;

  buffer<int, 1> in_buf({N});
  in_buf.allocate();
  for (int i = 0; i < N; ++i) {
    in_buf(i) = i;
  }

  buffer<int, 1> out_buf({N});
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  p.evaluate(inputs, outputs, eval_ctx);

  for (int i = 0; i < N; ++i) {
    ASSERT_EQ(out_buf(i), 4 * i + 1);
  }

  ASSERT_EQ(eval_ctx.heap.allocs.size(), may_alias ? 0 : 2);
}

TEST(split_output, cannot_alias) {
  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(short));
  auto out1 = buffer_expr::make(ctx, "out1", 2, sizeof(short));
  auto out2 = buffer_expr::make(ctx, "out2", 2, sizeof(short));

  auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(short));

  // If we want to alias intermediate buffer to the output buffer,
  // we need to tell aliaser that output is unfolded and it's safe to alias.
  for (auto i : {in, out1, out2}) {
    i->dim(0).fold_factor = dim::unfolded;
    i->dim(1).fold_factor = dim::unfolded;
  }

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  // This pipeline is tempted to alias the intermediate to the output, but it isn't safe because we don't know it's big
  // enough.
  func add = func::make(add_1<short>, {{{in, {point(x), point(y)}}}}, {{{intm, {x, y}}}});
  func split1 = func::make_copy({intm, {point(x), point(y)}}, {out1, {x, y}}, eval_ctx.copy);
  func split2 = func::make_copy({intm, {point(x), point(y) + out1->dim(1).extent()}}, {out2, {x, y}}, eval_ctx.copy);
  pipeline p = build_pipeline(ctx, {in}, {out1, out2});

  // Run the pipeline.
  const int W = 20;
  const int H1 = 4;
  const int H2 = 7;
  buffer<short, 2> in_buf({W, H1 + H2});
  init_random(in_buf);

  buffer<short, 2> out1_buf({W, H1});
  buffer<short, 2> out2_buf({W, H2});
  out1_buf.allocate();
  out2_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out1_buf, &out2_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H1; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(out1_buf(x, y), in_buf(x, y) + 1);
    }
  }

  for (int y = 0; y < H2; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(out2_buf(x, y), in_buf(x, y + H1) + 1);
    }
  }

  ASSERT_EQ(eval_ctx.heap.allocs.size(), 1);
  ASSERT_EQ(eval_ctx.copy_calls, 2);
}

class multiple_uses : public testing::TestWithParam<std::tuple<int, bool>> {};

INSTANTIATE_TEST_SUITE_P(alias_split, multiple_uses, testing::Combine(testing::Values(0, 1), testing::Bool()),
    test_params_to_string<multiple_uses::ParamType>);

TEST_P(multiple_uses, cannot_alias) {
  const int in_place = std::get<0>(GetParam());
  const bool split = std::get<1>(GetParam());
  // Make the pipeline
  node_context ctx;

  // In the pipeline:
  // in -> a -> b -> out
  //       a -> c
  //
  // We could try to alias a to b or c, but it wouldn't be valid, because it is used more than once.

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(short));

  auto a = buffer_expr::make(ctx, "a", 2, sizeof(short));
  auto b = buffer_expr::make(ctx, "b", 2, sizeof(short));
  auto c = buffer_expr::make(ctx, "c", 2, sizeof(short));

  var x(ctx, "x");
  var y(ctx, "y");

  func in_a = func::make(add_1<short>, {{in, {point(x), point(y)}}}, {{a, {x, y}}});
  func a_b = func::make(add_1<short>, {{a, {point(x), point(y)}}}, {{b, {x, y}}},
      call_stmt::attributes{.allow_in_place = in_place == 0 ? 0x1 : 0, .name = "a_b"});
  func a_c = func::make(add_1<short>, {{a, {point(x), point(y)}}}, {{c, {x, y}}},
      call_stmt::attributes{.allow_in_place = in_place == 1 ? 0x1 : 0, .name = "a_c"});

  func sub = func::make(subtract<short>, {{b, {point(x), point(y)}}, {c, {point(x), point(y)}}}, {{out, {x, y}}});

  if (split) {
    sub.loops({{y}});
  }

  pipeline p = build_pipeline(ctx, {in}, {out});

  // Run the pipeline.
  const int W = 20;
  const int H = 10;
  buffer<short, 2> in_buf({W, H});
  init_random(in_buf);

  buffer<short, 2> out_buf({W, H});
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(out_buf(x, y), 0);
    }
  }
}

TEST_P(multiple_uses, cannot_alias_output) {
  const int in_place = std::get<0>(GetParam());
  const bool split = std::get<1>(GetParam());
  if (split) GTEST_SKIP();

  // Make the pipeline
  node_context ctx;

  // In the pipeline:
  // in -> a -> b
  //       a -> c
  // We could try to alias a to b or c, but it wouldn't be valid, because it is used more than once.

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(short));

  auto a = buffer_expr::make(ctx, "a", 2, sizeof(short));
  auto b = buffer_expr::make(ctx, "b", 2, sizeof(short));
  auto c = buffer_expr::make(ctx, "c", 2, sizeof(short));

  b->dim(0).fold_factor = dim::unfolded;
  b->dim(1).fold_factor = dim::unfolded;

  var x(ctx, "x");
  var y(ctx, "y");

  func in_a = func::make(add_1<short>, {{in, {point(x), point(y)}}}, {{a, {x, y}}});
  func a_b = func::make(add_1<short>, {{a, {point(x), point(y)}}}, {{b, {x, y}}},
      call_stmt::attributes{.allow_in_place = in_place == 0 ? 0x1 : 0, .name = "a_b"});
  func a_c = func::make(add_1<short>, {{a, {point(x), point(y)}}}, {{c, {x, y}}},
      call_stmt::attributes{.allow_in_place = in_place == 1 ? 0x1 : 0, .name = "a_c"});

  pipeline p = build_pipeline(ctx, {in}, {b, c});

  // Run the pipeline.
  const int W = 20;
  const int H = 10;
  buffer<short, 2> in_buf({W, H});
  init_random(in_buf);

  buffer<short, 2> b_buf({W, H});
  buffer<short, 2> c_buf({W, H});
  b_buf.allocate();
  c_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&b_buf, &c_buf};
  test_context eval_ctx;
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(b_buf(x, y), in_buf(x, y) + 2);
      ASSERT_EQ(c_buf(x, y), in_buf(x, y) + 2);
    }
  }
}

TEST_P(multiple_uses, cannot_alias_input_output) {
  const int in_place = std::get<0>(GetParam());
  const bool split = std::get<1>(GetParam());
  if (split) GTEST_SKIP();

  // Make the pipeline
  node_context ctx;

  // In the pipeline:
  //
  //   in -> a -> b -> c
  //
  // where a and c are both outputs, we can't compute b in place with a, because it corrupts the value of a, which is an
  // output.

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(short));

  auto a = buffer_expr::make(ctx, "a", 2, sizeof(short));
  auto b = buffer_expr::make(ctx, "b", 2, sizeof(short));
  auto c = buffer_expr::make(ctx, "b", 2, sizeof(short));

  b->dim(0).fold_factor = dim::unfolded;
  b->dim(1).fold_factor = dim::unfolded;

  var x(ctx, "x");
  var y(ctx, "y");

  func in_a = func::make(add_1<short>, {{in, {point(x), point(y)}}}, {{a, {x, y}}});
  func a_b = func::make(add_1<short>, {{a, {point(x), point(y)}}}, {{b, {x, y}}},
      call_stmt::attributes{.allow_in_place = in_place == 0 ? 0x1 : 0, .name = "a_b"});
  func b_c = func::make(add_1<short>, {{b, {point(x), point(y)}}}, {{c, {x, y}}}, call_stmt::attributes{.name = "b_c"});

  pipeline p = build_pipeline(ctx, {in}, {a, c});

  // Run the pipeline.
  const int W = 20;
  const int H = 10;
  buffer<short, 2> in_buf({W, H});
  init_random(in_buf);

  buffer<short, 2> a_buf({W, H});
  buffer<short, 2> c_buf({W, H});
  a_buf.allocate();
  c_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&a_buf, &c_buf};
  test_context eval_ctx;
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(a_buf(x, y), in_buf(x, y) + 1);
      ASSERT_EQ(c_buf(x, y), in_buf(x, y) + 3);
    }
  }
}

TEST(reused_in_loop, cannot_alias) {
  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));

  auto sum_in = buffer_expr::make(ctx, "sum_in", 1, sizeof(int));
  auto sum_in_1 = buffer_expr::make(ctx, "sum_in_1", 1, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(int));

  var x(ctx, "x");
  var y(ctx, "y");

  func sum_y = func::make(
      [](const buffer<const int>& in, const buffer<int>& sum_in) -> index_t {
        for (index_t x = sum_in.dim(0).begin(); x < sum_in.dim(0).end(); ++x) {
          sum_in(x) = 0;
          for (index_t y = in.dim(1).begin(); y < in.dim(1).end(); ++y) {
            sum_in(x) += in(x, y);
          }
        }
        return 0;
      },
      {{in, {point(x), in->dim(1).bounds}}}, {{sum_in, {x}}});

  func add = func::make(add_1<int>, {{sum_in, {point(x)}}}, {{sum_in_1, {x}}},
      call_stmt::attributes{.allow_in_place = true, .name = "add_1"});

  func diff = func::make(
      [](const buffer<const int>& in, const buffer<const int>& sum_in_1, const buffer<int>& out) -> index_t {
        for (index_t x = out.dim(0).begin(); x < out.dim(0).end(); ++x) {
          for (index_t y = out.dim(1).begin(); y < out.dim(1).end(); ++y) {
            out(x, y) = in(x, y) - sum_in_1(x);
          }
        }
        return 0;
      },
      {{in, {point(x), point(y)}}, {sum_in_1, {point(x), point(y)}}}, {{out, {x, y}}},
      call_stmt::attributes{.allow_in_place = true, .name = "sub"});

  sum_y.compute_root();
  diff.loops({{x, 1}});

  pipeline p = build_pipeline(ctx, {in}, {out});

  // Run the pipeline.
  const int W = 20;
  const int H = 10;
  buffer<int, 2> in_buf({W, H});
  init_random(in_buf);

  buffer<int, 2> out_buf({W, H});
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  p.evaluate(inputs, outputs, eval_ctx);

  for (int x = 0; x < W; ++x) {
    int sum_in_y_1 = 1;
    for (int y = 0; y < H; ++y) {
      sum_in_y_1 += in_buf(x, y);
    }

    for (int y = 0; y < H; ++y) {
      ASSERT_EQ(in_buf(x, y) - sum_in_y_1, out_buf(x, y));
    }
  }
}

TEST(multiple_producers, cannot_alias) {
  // Make the pipeline
  node_context ctx;

  // This pipeline contains a concatenate of two stages, followed by a consumer. It was tempting for the copy aliaser
  // to alias the concatenate buffer to one of the producers for it, but this is not correct without being able to alias
  // both of the producers.
  auto in1 = buffer_expr::make(ctx, "in1", 2, sizeof(short));
  auto in2 = buffer_expr::make(ctx, "in2", 2, sizeof(short));

  auto a = buffer_expr::make(ctx, "a", 2, sizeof(short));
  auto b = buffer_expr::make(ctx, "b", 2, sizeof(short));
  auto c = buffer_expr::make(ctx, "c", 2, sizeof(short));
  auto d = buffer_expr::make(ctx, "d", 2, sizeof(short));

  var x(ctx, "x");
  var y(ctx, "y");

  func in1_a = func::make(add_1<short>, {{in1, {point(x), point(y)}}}, {{a, {x, y}}});
  func in2_b = func::make(multiply_2<short>, {{in2, {point(x), point(y)}}}, {{b, {x, y}}});

  func concat =
      func::make_concat({a, b}, {c, {x, y}}, 1, {0, in1->dim(1).extent(), in1->dim(1).extent() + in2->dim(1).extent()});

  func c_d = func::make(add_1<short>, {{c, {point(x), point(y)}}}, {{d, {x, y}}});

  pipeline p = build_pipeline(ctx, {in1, in2}, {d});

  // Run the pipeline.
  const int W = 20;
  const int H = 5;
  buffer<short, 2> in1_buf({W, H});
  buffer<short, 2> in2_buf({W, H});
  init_random(in1_buf);
  init_random(in2_buf);

  buffer<short, 2> d_buf({W, H * 2});
  d_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in1_buf, &in2_buf};
  const raw_buffer* outputs[] = {&d_buf};
  test_context eval_ctx;
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(d_buf(x, y), in1_buf(x, y) + 2);
      ASSERT_EQ(d_buf(x, y + H), in2_buf(x, y) * 2 + 1);
    }
  }
}

TEST(cannot_alias, padded_constant) {
  const int padding_value = 3;

  // Make the pipeline
  node_context ctx;

  const int W = 10;
  const int H = 7;
  buffer<char, 2> in_buf({W - 2, H - 2});
  init_random(in_buf);

  auto in = buffer_expr::make_constant(ctx, "in", raw_buffer::make_copy(in_buf));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(char));
  auto padded_in = buffer_expr::make(ctx, "padded_intm", 2, sizeof(char));
  auto padding = buffer_expr::make_scalar<char>(ctx, "padding", padding_value);

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  func crop = func::make_copy(
      {in, {point(x), point(y)}, in->bounds()}, {padded_in, {x, y}}, {padding, {point(x), point(y)}}, eval_ctx.copy);
  func copy_out = func::make(opaque_copy<char>, {{padded_in, {point(x), point(y)}}}, {{out, {x, y}}});

  pipeline p = build_pipeline(ctx, {in}, {out});

  // Run the pipeline
  buffer<char, 2> out_buf({W, H});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      if (in_buf.contains(x, y)) {
        ASSERT_EQ(out_buf(x, y), in_buf(x, y));
      } else {
        ASSERT_EQ(out_buf(x, y), padding_value);
      }
    }
  }

  ASSERT_EQ(eval_ctx.heap.allocs.size(), 1);
  ASSERT_EQ(eval_ctx.copy_calls, 1);
}

class constrained_stencil : public testing::TestWithParam<int> {};

INSTANTIATE_TEST_SUITE_P(alias_split, constrained_stencil, testing::Values(1, 5));

TEST_P(constrained_stencil, cannot_alias) {
  const int S = GetParam();
  const int D = 1;
  const int K = 5;

  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 1, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(short));

  in->dim(0).fold_factor = dim::unfolded;

  auto in_copy = buffer_expr::make(ctx, "in_copy", 1, sizeof(short));
  auto stencil = buffer_expr::make(ctx, "stencil", 2, sizeof(short));

  stencil->dim(0).stride = sizeof(short);
  stencil->dim(1).stride = sizeof(short) * K;

  var x(ctx, "x");
  var dx(ctx, "dx");
  test_context eval_ctx;

  // This test computes the following stencil operation, in this case a convolution with a kernel of 1s:
  //
  //  for i in [0, N):
  //    for k in [0, K):
  //      out[i] += in[i * S + k * D]
  //
  // Using the following approach:
  // 1. Make a copy of the input such that stencil(x, dx) = in(x * S + dx * D)
  // 2. Compute a reduction of the dx dimension
  //
  // We expect slinky to alias the copy.
  func pre_copy = func::make(opaque_copy<short>, {{in, {point(x)}}}, {{in_copy, {x}}});
  func stencil_copy = func::make_copy({in_copy, {point(x * S + dx * D)}}, {stencil, {dx, x}}, eval_ctx.copy);
  func post_copy = func::make(opaque_copy<short>, {{stencil, {point(dx), point(x)}}}, {{out, {dx, x}}});

  pipeline p = build_pipeline(ctx, {in}, {out});

  // Run the pipeline.

  const int N = 10;

  buffer<short, 2> out_buf({K, N});
  out_buf.allocate();

  buffer<short, 1> in_buf({(N - 1) * S + (K - 1) * D + 1});
  init_random(in_buf);

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K; ++k) {
      ASSERT_EQ(out_buf(k, n), in_buf(n * S + k * D));
    }
  }

  // We can't alias the copy because the stencil is required to be contiguous.
  ASSERT_EQ(eval_ctx.heap.allocs.size(), 2);
  ASSERT_EQ(eval_ctx.copy_calls, 1);
}

TEST(padded_reshape, cannot_alias_pad) {
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(int));

  auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(int));
  auto intm2 = buffer_expr::make(ctx, "intm2", 2, sizeof(int));
  auto zero = buffer_expr::make_scalar(ctx, "zero", 0);

  // intm has a stride constraint.
  intm->dim(0).stride = sizeof(int);
  intm->dim(1).stride = sizeof(int) * intm->dim(0).extent();

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  call_stmt::attributes attrs;
  attrs.name = "memcpy";
  // Hopefully this just aliases and is a no-op.
  attrs.allow_in_place = 0x1;

  func reshape = func::make(opaque_copy<int>, {{in, {point(x), point(y)}}}, {{intm, {x, y}}}, attrs);
  func pad = func::make_copy({intm, {point(x), point(y)}, in->bounds()}, {intm2, {x, y}}, {zero}, eval_ctx.copy);
  func op = func::make(add_1<int>, {{intm2, {point(x), point(y)}}}, {{out, {x, y}}});

  reshape.compute_root();
  op.loops({{y, 1}});
  intm2->store_at({&op, y});

  pipeline p = build_pipeline(ctx, {in}, {out});

  const int W = 10;
  const int H = 12;

  buffer<int, 2> in_buf({W - 2, H - 3});
  init_random(in_buf);

  buffer<int, 2> out_buf({W, H});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx));

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      if (in_buf.contains(x, y)) {
        ASSERT_EQ(out_buf(x, y), in_buf(x, y) + 1);
      } else {
        ASSERT_EQ(out_buf(x, y), 1);
      }
    }
  }

  // The reshape should alias, but the padding should not, because doing so would violate the stride constraint of the
  // reshape output.
  ASSERT_EQ(eval_ctx.heap.allocs.size(), H);
}

// Very similar to the above, but with a stencil copy consuming the pad op, and the first copy can be either a reshape
// or copy.
class padded_stencil : public testing::TestWithParam<bool> {};

INSTANTIATE_TEST_SUITE_P(copy_type, padded_stencil, testing::Bool());

TEST_P(padded_stencil, cannot_alias) {
  const bool contiguous = GetParam();
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 1, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 1, sizeof(short));

  auto copied = buffer_expr::make(ctx, "copied", 1, sizeof(short));
  auto padded = buffer_expr::make(ctx, "padded", 1, sizeof(short));
  auto stencil = buffer_expr::make(ctx, "stencil", 2, sizeof(short));
  auto zero = buffer_expr::make_scalar<short>(ctx, "zero", 0);

  copied->dim(0).bounds = in->dim(0).bounds;

  var y(ctx, "y");
  var k(ctx, "k");

  func copy_in;
  if (contiguous) {
    call_stmt::attributes attrs;
    attrs.name = "memcpy";
    copy_in = func::make(opaque_copy<short>, {{in, {point(y)}}}, {{copied, {y}}}, attrs);
  } else {
    copy_in = func::make_copy({in, {point(y)}}, {copied, {y}});
  }
  func pad = func::make_copy({copied, {point(y)}, in->bounds()}, {padded, {y}}, {zero});
  func stencil_copy = func::make_copy({padded, {point(y + k - 1)}}, {stencil, {y, k}});
  func reduce = func::make(
      [](const buffer<const short>& in, const buffer<short>& out) { return sum<short>(in, out, {{1, 0, 2}}); },
      {{stencil, {point(y), bounds(0, 2)}}}, {{out, {y}}});

  copy_in.compute_root();
  reduce.loops({{y, 1}});
  stencil_copy.compute_at({&reduce, y});
  pad.compute_at({&reduce, y});
  padded->store_at({&reduce, y});
  stencil->store_at({&reduce, y});

  pipeline p = build_pipeline(ctx, {in}, {out});

  const int H = 30;
  buffer<short, 1> in_buf({H});
  buffer<short, 1> out_buf({H});

  init_random(in_buf);
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    short correct = 0;
    for (int dk = 0; dk <= 2; ++dk) {
      int sy = y + dk - 1;
      if (0 <= sy && sy < H) {
        correct += in_buf(sy);
      }
    }
    ASSERT_EQ(correct, out_buf(y));
  }

  // copied cannot alias in (grown allocation), so it gets its own allocation.
  ASSERT_EQ(eval_ctx.heap.allocs.size(), 1);
}

class stride_propagation : public testing::TestWithParam<bool> {};

INSTANTIATE_TEST_SUITE_P(constrain_outer, stride_propagation, testing::Bool());

TEST_P(stride_propagation, padded) {
  const bool constrain_outer = GetParam();

  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(int));

  auto intm1 = buffer_expr::make(ctx, "intm1", 2, sizeof(int));
  auto intm2 = buffer_expr::make(ctx, "intm2", 2, sizeof(int));

  intm1->dim(0).stride = sizeof(int);
  if (constrain_outer) {
    intm1->dim(1).stride = sizeof(int) * in->dim(0).extent();
  }

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  func add1 = func::make(add_1<int>, {{in, {point(x), point(y)}}}, {{intm1, {x, y}}});

  auto padding = buffer_expr::make_scalar<int>(ctx, "padding", 0);
  func pad = func::make_copy({intm1, {point(x - 1), point(y - 1)}, in->bounds()}, {intm2, {x, y}},
      {padding, {point(x), point(y)}}, eval_ctx.copy);

  func copy_out = func::make_copy({intm2, {point(x), point(y)}}, {out, {x, y}}, eval_ctx.copy);

  pipeline p = build_pipeline(ctx, {in}, {out});

  // Run the pipeline.
  const int W = 8;
  const int H = 8;
  buffer<int, 2> in_buf({W, H});
  init_random(in_buf);

  buffer<int, 2> out_buf({W + 2, H + 2});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx));

  // Verify results.
  for (int y = 0; y < H + 2; ++y) {
    for (int x = 0; x < W + 2; ++x) {
      if (x >= 1 && x < W + 1 && y >= 1 && y < H + 1) {
        ASSERT_EQ(out_buf(x, y), in_buf(x - 1, y - 1) + 1);
      } else {
        ASSERT_EQ(out_buf(x, y), 0);  // Padding
      }
    }
  }

  ASSERT_EQ(eval_ctx.heap.allocs.size(), constrain_outer ? 2 : 1);
}

TEST_P(stride_propagation, cropped) {
  const bool constrain_outer = GetParam();

  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(int));
  auto out_full = buffer_expr::make(ctx, "out_full", 2, sizeof(int));

  auto intm1 = buffer_expr::make(ctx, "intm1", 2, sizeof(int));
  auto intm2 = buffer_expr::make(ctx, "intm2", 2, sizeof(int));

  const int W = 8;
  const int H = 8;

  intm2->dim(0).stride = sizeof(int);
  if (constrain_outer) {
    intm2->dim(1).stride = sizeof(int) * intm2->dim(0).extent();
  }

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  func add1 = func::make(add_1<int>, {{in, {point(x), point(y)}}}, {{intm1, {x, y}}});

  // Crop copy (no padding): intm2[x, y] = intm1[x + 1, y + 1]. intm2 is smaller than intm1.
  func crop = func::make_copy({intm1, {point(x + 1), point(y + 1)}}, {intm2, {x, y}}, eval_ctx.copy);

  func copy_out = func::make_copy({intm2, {point(x), point(y)}}, {out, {x, y}}, eval_ctx.copy);

  // A second consumer of intm1 that requires its full bounds. This requires intm1 to be larger than intm2.
  func copy_full = func::make_copy({intm1, {point(x), point(y)}}, {out_full, {x, y}}, eval_ctx.copy);

  pipeline p = build_pipeline(ctx, {in}, {out, out_full});

  buffer<int, 2> in_buf({W + 2, H + 2});
  init_random(in_buf);

  buffer<int, 2> out_buf({W, H});
  out_buf.allocate();

  buffer<int, 2> out_full_buf({W + 2, H + 2});
  out_full_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf, &out_full_buf};
  ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx));

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(out_buf(x, y), in_buf(x + 1, y + 1) + 1);
    }
  }
  for (int y = 0; y < H + 2; ++y) {
    for (int x = 0; x < W + 2; ++x) {
      ASSERT_EQ(out_full_buf(x, y), in_buf(x, y) + 1);
    }
  }

  ASSERT_EQ(eval_ctx.heap.allocs.size(), constrain_outer ? 2 : 1);
}

TEST(batched_memcpy, aliases_slice_in_loop) {
  constexpr int D0 = 4;
  constexpr int D1 = 2;
  constexpr int D = D0 * D1;
  constexpr int C = 4;
  constexpr int G = 3;

  for (bool no_checks : {false, true}) {
    node_context ctx;
    auto in = buffer_expr::make(ctx, "in", 3, sizeof(int));
    auto out_full = buffer_expr::make(ctx, "out_full", 3, sizeof(int));
    auto reshaped = buffer_expr::make(ctx, "reshaped", 4, sizeof(int));
    auto out = buffer_expr::make(ctx, "out", 4, sizeof(int));

    out_full->dim(0).bounds = {0, D - 1};
    out_full->dim(0).stride = sizeof(int);
    for (int i = 0; i < 3; ++i) out_full->dim(i).fold_factor = dim::unfolded;

    reshaped->dim(0).bounds = {0, D0 - 1};
    reshaped->dim(1).bounds = {0, D1 - 1};
    reshaped->dim(0).stride = sizeof(int);
    reshaped->dim(1).stride = sizeof(int) * D0;
    for (int i = 0; i < 4; ++i) reshaped->dim(i).fold_factor = dim::unfolded;

    var d(ctx, "d"), d0(ctx, "d0"), d1(ctx, "d1"), c(ctx, "c"), g(ctx, "g");

    func prod = func::make(add_1<int>, {{in, {point(d), point(c), point(g)}}}, {{out_full, {d, c, g}}});

    call_stmt::attributes attrs;
    attrs.name = "memcpy";
    attrs.input_min_ranks = {1};
    attrs.output_min_ranks = {2};
    func reshape = func::make(
        [](const buffer<const int>&, const buffer<int>&) -> index_t {
          ADD_FAILURE() << "batched memcpy slice should have been aliased away";
          return 1;
        },
        {{out_full, {{0, D - 1}, point(c), point(g)}}}, {{reshaped, {d0, d1, c, g}}}, attrs);

    func consume =
        func::make(add_1<int>, {{reshaped, {point(d0), point(d1), point(c), point(g)}}}, {{out, {d0, d1, c, g}}});

    prod.compute_root();
    consume.loops({{g, 1}});
    reshape.compute_at({&consume, g});
    reshaped->store_at({&consume, g});

    build_options opts;
    opts.no_checks = no_checks;
    pipeline p = build_pipeline(ctx, {in}, {out_full, out}, opts);

    buffer<int, 3> in_buf({D, C, G});
    init_random(in_buf);
    buffer<int, 3> out_full_buf({D, C, G});
    out_full_buf.allocate();
    // Only consume the first 2 rows of C for each group G, leaving a gap vs out_full.
    constexpr int C_sub = 2;
    buffer<int, 4> out_buf({D0, D1, C_sub, G});
    out_buf.allocate();

    const raw_buffer* inputs[] = {&in_buf};
    const raw_buffer* outputs[] = {&out_full_buf, &out_buf};
    test_context eval_ctx;
    ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx)) << "no_checks=" << no_checks;

    for (int gi = 0; gi < G; ++gi) {
      for (int ci = 0; ci < C_sub; ++ci) {
        for (int j = 0; j < D1; ++j) {
          for (int i = 0; i < D0; ++i) {
            ASSERT_EQ(out_buf(i, j, ci, gi), in_buf(j * D0 + i, ci, gi) + 2)
                << "no_checks=" << no_checks << " at (" << i << "," << j << "," << ci << "," << gi << ")";
          }
        }
      }
    }
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 0) << "no_checks=" << no_checks;
  }
}

TEST(batched_memcpy, aliases_partial_batch_no_loop) {
  constexpr int D0 = 4;
  constexpr int D1 = 2;
  constexpr int D = D0 * D1;
  constexpr int C = 4;
  constexpr int C_sub = 1;

  node_context ctx;
  auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
  auto out_full = buffer_expr::make(ctx, "out_full", 2, sizeof(int));
  auto reshaped = buffer_expr::make(ctx, "reshaped", 3, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 3, sizeof(int));

  out_full->dim(0).bounds = {0, D - 1};
  out_full->dim(0).stride = sizeof(int);
  for (int i = 0; i < 2; ++i) out_full->dim(i).fold_factor = dim::unfolded;

  reshaped->dim(0).bounds = {0, D0 - 1};
  reshaped->dim(1).bounds = {0, D1 - 1};
  reshaped->dim(0).stride = sizeof(int);
  reshaped->dim(1).stride = sizeof(int) * D0;
  for (int i = 0; i < 3; ++i) reshaped->dim(i).fold_factor = dim::unfolded;

  var d(ctx, "d"), d0(ctx, "d0"), d1(ctx, "d1"), c(ctx, "c");

  func prod = func::make(add_1<int>, {{in, {point(d), point(c)}}}, {{out_full, {d, c}}});

  call_stmt::attributes attrs;
  attrs.name = "memcpy";
  attrs.input_min_ranks = {1};
  attrs.output_min_ranks = {2};
  func reshape = func::make(
      [](const buffer<const int>&, const buffer<int>&) -> index_t {
        ADD_FAILURE() << "partial-batch memcpy should have been aliased away";
        return 1;
      },
      {{out_full, {{0, D - 1}, point(c)}}}, {{reshaped, {d0, d1, c}}}, attrs);

  func consume = func::make(add_1<int>, {{reshaped, {point(d0), point(d1), point(c)}}}, {{out, {d0, d1, c}}});

  pipeline p = build_pipeline(ctx, {in}, {out_full, out});

  buffer<int, 2> in_buf({D, C});
  init_random(in_buf);
  buffer<int, 2> out_full_buf({D, C});
  out_full_buf.allocate();
  buffer<int, 3> out_buf({D0, D1, C_sub});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_full_buf, &out_buf};
  test_context eval_ctx;
  ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx));
  for (int j = 0; j < D1; ++j) {
    for (int i = 0; i < D0; ++i) {
      ASSERT_EQ(out_buf(i, j, 0), in_buf(j * D0 + i, 0) + 2);
    }
  }
  ASSERT_EQ(eval_ctx.heap.allocs.size(), 0);
}

TEST(batched_memcpy, aliases_forward_dynamic_inner) {
  constexpr int D0 = 4;
  constexpr int D1 = 2;
  constexpr int D = D0 * D1;
  constexpr int C = 5;

  node_context ctx;
  auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
  auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 3, sizeof(int));

  // Leave in->dim(0) and intm->dim(0) dynamic (like YNNPACK split_dim).
  intm->dim(0).bounds = {0, in->dim(0).max()};
  intm->dim(0).stride = sizeof(int);
  for (int i = 0; i < 2; ++i) intm->dim(i).fold_factor = dim::unfolded;

  out->dim(0).bounds = {0, D0 - 1};
  out->dim(1).bounds = {0, D1 - 1};
  out->dim(0).stride = sizeof(int);
  out->dim(1).stride = sizeof(int) * D0;
  for (int i = 0; i < 3; ++i) out->dim(i).fold_factor = dim::unfolded;

  var d(ctx, "d"), d0(ctx, "d0"), d1(ctx, "d1"), c(ctx, "c");

  func prod = func::make(add_1<int>, {{in, {point(d), point(c)}}}, {{intm, {d, c}}});

  call_stmt::attributes attrs;
  attrs.name = "memcpy";
  attrs.input_min_ranks = {1};
  attrs.output_min_ranks = {2};
  func reshape = func::make(
      [](const buffer<const int>&, const buffer<int>&) -> index_t {
        ADD_FAILURE() << "forward batched memcpy should have been aliased away";
        return 1;
      },
      {{intm, {{0, in->dim(0).max()}, point(c)}}}, {{out, {d0, d1, c}}}, attrs);

  pipeline p = build_pipeline(ctx, {in}, {out});

  buffer<int, 2> in_buf({D, C});
  init_random(in_buf);
  buffer<int, 3> out_buf({D0, D1, C});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx));

  for (int ci = 0; ci < C; ++ci) {
    for (int j = 0; j < D1; ++j) {
      for (int i = 0; i < D0; ++i) {
        ASSERT_EQ(out_buf(i, j, ci), in_buf(j * D0 + i, ci) + 1);
      }
    }
  }
  ASSERT_EQ(eval_ctx.heap.allocs.size(), 0);
}

TEST(batched_memcpy, cannot_alias_incompatible_outer_stride) {
  constexpr int D0 = 4;
  constexpr int D1 = 2;
  constexpr int D = D0 * D1;
  constexpr int C = 4;
  constexpr int C_sub = 2;
  constexpr int G = 3;

  node_context ctx;
  auto in = buffer_expr::make(ctx, "in", 3, sizeof(int));
  auto reshaped = buffer_expr::make(ctx, "reshaped", 4, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 4, sizeof(int));

  in->dim(0).bounds = {0, D - 1};
  in->dim(0).stride = sizeof(int);
  in->dim(1).stride = sizeof(int) * D;
  in->dim(2).stride = sizeof(int) * D * C;

  // Require `reshaped` to be tightly packed across `C_sub`, which conflicts with `in`'s stride `D * C`.
  reshaped->dim(0).bounds = {0, D0 - 1};
  reshaped->dim(1).bounds = {0, D1 - 1};
  reshaped->dim(0).stride = sizeof(int);
  reshaped->dim(1).stride = sizeof(int) * D0;
  reshaped->dim(2).stride = sizeof(int) * D;
  reshaped->dim(3).stride = sizeof(int) * D * C_sub;

  var d0(ctx, "d0"), d1(ctx, "d1"), c(ctx, "c"), g(ctx, "g");
  int calls = 0;
  call_stmt::attributes attrs;
  attrs.name = "memcpy";
  attrs.input_min_ranks = {1};
  attrs.output_min_ranks = {2};
  func reshape = func::make(
      [&](const buffer<const int>& src, const buffer<int>& dst) -> index_t {
        ++calls;
        for (index_t gi = dst.dim(3).min(); gi <= dst.dim(3).max(); ++gi) {
          for (index_t ci = dst.dim(2).min(); ci <= dst.dim(2).max(); ++ci) {
            for (int j = 0; j < D1; ++j) {
              for (int i = 0; i < D0; ++i) {
                dst(i, j, ci, gi) = src(j * D0 + i, ci, gi);
              }
            }
          }
        }
        return 0;
      },
      {{in, {{0, D - 1}, point(c), point(g)}}}, {{reshaped, {d0, d1, c, g}}}, attrs);

  func consume =
      func::make(add_1<int>, {{reshaped, {point(d0), point(d1), point(c), point(g)}}}, {{out, {d0, d1, c, g}}});

  pipeline p = build_pipeline(ctx, {in}, {out});

  buffer<int, 3> in_buf({D, C, G});
  init_random(in_buf);
  buffer<int, 4> out_buf({D0, D1, C_sub, G});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx));
  ASSERT_EQ(calls, 1);
  ASSERT_EQ(eval_ctx.heap.allocs.size(), 1);
  for (int gi = 0; gi < G; ++gi) {
    for (int ci = 0; ci < C_sub; ++ci) {
      for (int j = 0; j < D1; ++j) {
        for (int i = 0; i < D0; ++i) {
          ASSERT_EQ(out_buf(i, j, ci, gi), in_buf(j * D0 + i, ci, gi) + 1);
        }
      }
    }
  }
}

TEST(batched_memcpy, cannot_alias_mismatched_min_ranks) {
  constexpr int D0 = 4;
  constexpr int D1 = 2;
  constexpr int D = D0 * D1;
  constexpr int C = 3;

  node_context ctx;
  auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
  auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 3, sizeof(int));

  intm->dim(0).bounds = {0, D - 1};
  intm->dim(0).stride = sizeof(int);
  out->dim(0).bounds = {0, D0 - 1};
  out->dim(1).bounds = {0, D1 - 1};
  out->dim(0).stride = sizeof(int);
  out->dim(1).stride = sizeof(int) * D0;

  var d(ctx, "d"), d0(ctx, "d0"), d1(ctx, "d1"), c(ctx, "c");
  func prod = func::make(add_1<int>, {{in, {point(d), point(c)}}}, {{intm, {d, c}}});

  int calls = 0;
  call_stmt::attributes attrs;
  attrs.name = "memcpy";
  // Only input_min_ranks is set (output_min_ranks left unset -> INT_MAX); must not alias.
  attrs.input_min_ranks = {1};
  func reshape = func::make(
      [&](const buffer<const int>& src, const buffer<int>& dst) -> index_t {
        ++calls;
        for (index_t ci = dst.dim(2).min(); ci <= dst.dim(2).max(); ++ci) {
          for (int j = 0; j < D1; ++j) {
            for (int i = 0; i < D0; ++i) {
              dst(i, j, ci) = src(j * D0 + i, ci);
            }
          }
        }
        return 0;
      },
      {{intm, {{0, D - 1}, point(c)}}}, {{out, {d0, d1, c}}}, attrs);

  pipeline p = build_pipeline(ctx, {in}, {out});

  buffer<int, 2> in_buf({D, C});
  init_random(in_buf);
  buffer<int, 3> out_buf({D0, D1, C});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx));
  ASSERT_EQ(calls, 1);
  ASSERT_EQ(eval_ctx.heap.allocs.size(), 1);
}

TEST(batched_memcpy, empty_inner_slice_with_later_dim_gt_1) {
  constexpr int D1 = 2;
  constexpr int C = 3;

  node_context ctx;
  auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
  auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 3, sizeof(int));

  intm->dim(0).bounds = {0, in->dim(0).max()};
  intm->dim(0).stride = sizeof(int);
  for (int i = 0; i < 2; ++i) intm->dim(i).fold_factor = dim::unfolded;

  out->dim(0).bounds = {0, out->dim(0).max()};
  out->dim(1).bounds = {0, D1 - 1};
  out->dim(0).stride = sizeof(int);
  out->dim(1).stride = sizeof(int) * max(expr(1), out->dim(0).extent());
  for (int i = 0; i < 3; ++i) out->dim(i).fold_factor = dim::unfolded;

  var d(ctx, "d"), d0(ctx, "d0"), d1(ctx, "d1"), c(ctx, "c");
  func prod = func::make(add_1<int>, {{in, {point(d), point(c)}}}, {{intm, {d, c}}});

  call_stmt::attributes attrs;
  attrs.name = "memcpy";
  attrs.input_min_ranks = {1};
  attrs.output_min_ranks = {2};
  func reshape = func::make(
      [](const buffer<const int>&, const buffer<int>&) -> index_t { return 0; },
      {{intm, {{0, in->dim(0).max()}, point(c)}}}, {{out, {d0, d1, c}}}, attrs);

  pipeline p = build_pipeline(ctx, {in}, {out});

  buffer<int, 2> in_buf({0, C});
  in_buf.allocate();
  buffer<int, 3> out_buf({0, D1, C});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx));
}

TEST(batched_memcpy, point_inner_dim_unset_stride_and_zero_batch) {
  // 1. Point inner dim with unset stride must default to stride 0 instead of crashing `make_buffer`.
  {
    constexpr int C = 3;
    node_context ctx;
    auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
    auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(int));
    auto out = buffer_expr::make(ctx, "out", 3, sizeof(int));

    intm->dim(0).bounds = {0, 0};  // Point dim, stride intentionally left undefined.
    for (int i = 0; i < 2; ++i) intm->dim(i).fold_factor = dim::unfolded;

    out->dim(0).bounds = {0, 0};
    out->dim(1).bounds = {0, 0};
    for (int i = 0; i < 3; ++i) out->dim(i).fold_factor = dim::unfolded;

    var d(ctx, "d"), d0(ctx, "d0"), d1(ctx, "d1"), c(ctx, "c");
    func prod = func::make(add_1<int>, {{in, {point(d), point(c)}}}, {{intm, {d, c}}});

    call_stmt::attributes attrs;
    attrs.name = "memcpy";
    attrs.input_min_ranks = {1};
    attrs.output_min_ranks = {2};
    func reshape = func::make(
        [](const buffer<const int>&, const buffer<int>&) -> index_t {
          ADD_FAILURE() << "point-inner batched memcpy should have been aliased away";
          return 1;
        },
        {{intm, {{0, 0}, point(c)}}}, {{out, {d0, d1, c}}}, attrs);

    pipeline p = build_pipeline(ctx, {in}, {out});
    buffer<int, 2> in_buf({1, C});
    init_random(in_buf);
    buffer<int, 3> out_buf({1, 1, C});
    out_buf.allocate();
    const raw_buffer* inputs[] = {&in_buf};
    const raw_buffer* outputs[] = {&out_buf};
    test_context eval_ctx;
    ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx));
    for (int ci = 0; ci < C; ++ci) {
      ASSERT_EQ(out_buf(0, 0, ci), in_buf(0, ci) + 1);
    }
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 0);
  }

  // 2. Explicit zero-batch `min_ranks` must still run `check_inner_layout` (reject unset internal stride).
  {
    node_context ctx;
    auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
    auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(int));
    auto out = buffer_expr::make(ctx, "out", 2, sizeof(int));

    intm->dim(0).bounds = {0, 3};
    intm->dim(1).bounds = {0, 1};
    // intm->dim(0/1).stride intentionally left undefined.
    out->dim(0).bounds = {0, 3};
    out->dim(1).bounds = {0, 1};
    out->dim(0).stride = sizeof(int);
    out->dim(1).stride = sizeof(int) * 4;
    for (int i = 0; i < 2; ++i) out->dim(i).fold_factor = dim::unfolded;

    var x(ctx, "x"), y(ctx, "y");
    func prod = func::make(add_1<int>, {{in, {point(x), point(y)}}}, {{intm, {x, y}}});
    int calls = 0;
    call_stmt::attributes attrs;
    attrs.name = "memcpy";
    attrs.input_min_ranks = {2};
    attrs.output_min_ranks = {2};
    func reshape = func::make(
        [&](const buffer<const int>& src, const buffer<int>& dst) -> index_t {
          ++calls;
          for (int yi = 0; yi < 2; ++yi) {
            for (int xi = 0; xi < 4; ++xi) dst(xi, yi) = src(xi, yi);
          }
          return 0;
        },
        {{intm, {{0, 3}, {0, 1}}}}, {{out, {x, y}}}, attrs);

    pipeline p = build_pipeline(ctx, {in}, {out});
    buffer<int, 2> in_buf({4, 2});
    init_random(in_buf);
    buffer<int, 2> out_buf({4, 2});
    out_buf.allocate();
    const raw_buffer* inputs[] = {&in_buf};
    const raw_buffer* outputs[] = {&out_buf};
    test_context eval_ctx;
    ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx));
    ASSERT_EQ(calls, 1);
  }
}

TEST(batched_memcpy, cannot_alias_folded_batch_dim) {
  constexpr int D0 = 4;
  constexpr int D1 = 2;
  constexpr int D = D0 * D1;
  constexpr int F = 4;

  node_context ctx;
  auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
  auto reshaped = buffer_expr::make(ctx, "reshaped", 3, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 3, sizeof(int));

  in->dim(0).bounds = {0, D - 1};
  in->dim(0).stride = sizeof(int);
  in->dim(0).fold_factor = dim::unfolded;
  in->dim(1).fold_factor = F;

  reshaped->dim(0).bounds = {0, D0 - 1};
  reshaped->dim(1).bounds = {0, D1 - 1};
  reshaped->dim(0).stride = sizeof(int);
  reshaped->dim(1).stride = sizeof(int) * D0;
  for (int i = 0; i < 3; ++i) reshaped->dim(i).fold_factor = dim::unfolded;

  var d0(ctx, "d0"), d1(ctx, "d1"), c(ctx, "c");
  int calls = 0;
  call_stmt::attributes attrs;
  attrs.name = "memcpy";
  attrs.input_min_ranks = {1};
  attrs.output_min_ranks = {2};
  func reshape = func::make(
      [&](const buffer<const int>& src, const buffer<int>& dst) -> index_t {
        ++calls;
        for (index_t ci = dst.dim(2).min(); ci <= dst.dim(2).max(); ++ci) {
          for (int j = 0; j < D1; ++j) {
            for (int i = 0; i < D0; ++i) {
              dst(i, j, ci) = src(j * D0 + i, ci);
            }
          }
        }
        return 0;
      },
      {{in, {{0, D - 1}, point(c)}}}, {{reshaped, {d0, d1, c}}}, attrs);
  func consume = func::make(add_1<int>, {{reshaped, {point(d0), point(d1), point(c)}}}, {{out, {d0, d1, c}}});

  pipeline p = build_pipeline(ctx, {in}, {out});

  // Folded batch dim with bounds [1, 4] and fold_factor = 4 (crosses fold boundary, min mod 4 != 0).
  std::vector<int> backing(D * F);
  for (int i = 0; i < static_cast<int>(backing.size()); ++i) backing[i] = i + 10;
  buffer<int, 2> in_buf;
  in_buf.raw_buffer::base = backing.data();
  in_buf.dims[0] = dim(0, D - 1, sizeof(int), dim::unfolded);
  in_buf.dims[1] = dim(1, 4, sizeof(int) * D, F);

  buffer<int, 3> out_buf({D0, D1, 4});
  out_buf.dims[2].set_bounds(1, 4);
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx));
  ASSERT_EQ(calls, 1);
  ASSERT_EQ(eval_ctx.heap.allocs.size(), 1);
  for (int ci = 1; ci <= 4; ++ci) {
    for (int j = 0; j < D1; ++j) {
      for (int i = 0; i < D0; ++i) {
        ASSERT_EQ(out_buf(i, j, ci), backing[(ci % F) * D + j * D0 + i] + 1);
      }
    }
  }
}

TEST(batched_memcpy, transitive_pin_prevents_sibling_growth) {
  for (bool no_checks : {false, true}) {
    node_context ctx;
    auto in = buffer_expr::make(ctx, "in", 3, sizeof(int));
    auto u = buffer_expr::make(ctx, "u", 3, sizeof(int));
    auto t = buffer_expr::make(ctx, "t", 3, sizeof(int));
    auto reshaped = buffer_expr::make(ctx, "reshaped", 2, sizeof(int));
    auto out_r = buffer_expr::make(ctx, "out_r", 2, sizeof(int));
    auto out_pad = buffer_expr::make(ctx, "out_pad", 3, sizeof(int));

    // U is [0..3, 0..1, 0..1] (no explicit stride constraint on U so a sibling could try to grow it).
    t->dim(0).bounds = {0, 3};
    t->dim(1).bounds = {0, 1};
    t->dim(0).stride = sizeof(int);
    t->dim(1).stride = sizeof(int) * 4;
    for (int i = 0; i < 3; ++i) {
      u->dim(i).fold_factor = dim::unfolded;
      t->dim(i).fold_factor = dim::unfolded;
    }
    reshaped->dim(0).bounds = {0, 7};
    reshaped->dim(0).stride = sizeof(int);
    for (int i = 0; i < 2; ++i) reshaped->dim(i).fold_factor = dim::unfolded;

    var x(ctx, "x"), y(ctx, "y"), z(ctx, "z"), f(ctx, "f");
    func prod = func::make(add_1<int>, {{in, {point(x), point(y), point(z)}}}, {{u, {x, y, z}}});
    func copy_t = func::make_copy({u, {point(x), point(y), point(z)}}, {t, {x, y, z}});

    call_stmt::attributes attrs;
    attrs.name = "memcpy";
    attrs.input_min_ranks = {2};
    attrs.output_min_ranks = {1};
    func reshape = func::make(
        [](const buffer<const int>& src, const buffer<int>& dst) -> index_t {
          for (index_t zi = dst.dim(1).min(); zi <= dst.dim(1).max(); ++zi) {
            for (int yi = 0; yi < 2; ++yi) {
              for (int xi = 0; xi < 4; ++xi) dst(yi * 4 + xi, zi) = src(xi, yi, zi);
            }
          }
          return 0;
        },
        {{t, {{0, 3}, {0, 1}, point(z)}}}, {{reshaped, {f, z}}}, attrs);
    func consume_r = func::make(add_1<int>, {{reshaped, {point(f), point(z)}}}, {{out_r, {f, z}}});

    // Sibling padded copy requesting [0..5, 0..1, 0..1] from U.
    auto zero = buffer_expr::make_scalar<int>(ctx, "zero", 0);
    auto padded = buffer_expr::make(ctx, "padded", 3, sizeof(int));
    func pad = func::make_copy({u, {point(x), point(y), point(z)}, {{0, 3}, {0, 1}, {0, 1}}}, {padded, {x, y, z}},
                               {zero});
    func consume_pad = func::make(add_1<int>, {{padded, {point(x), point(y), point(z)}}}, {{out_pad, {x, y, z}}});

    prod.compute_root();
    copy_t.compute_root();
    reshape.compute_root();
    pad.compute_root();

    build_options opts;
    opts.no_checks = no_checks;
    pipeline p = build_pipeline(ctx, {in}, {out_r, out_pad}, opts);

    buffer<int, 3> in_buf({4, 2, 2});
    init_random(in_buf);
    buffer<int, 2> out_r_buf({8, 2});
    out_r_buf.allocate();
    buffer<int, 3> out_pad_buf({6, 2, 2});
    out_pad_buf.allocate();

    const raw_buffer* inputs[] = {&in_buf};
    const raw_buffer* outputs[] = {&out_r_buf, &out_pad_buf};
    test_context eval_ctx;
    ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx)) << "no_checks=" << no_checks;

    for (int zi = 0; zi < 2; ++zi) {
      for (int yi = 0; yi < 2; ++yi) {
        for (int xi = 0; xi < 4; ++xi) {
          ASSERT_EQ(out_r_buf(yi * 4 + xi, zi), in_buf(xi, yi, zi) + 2) << "no_checks=" << no_checks;
        }
      }
      for (int yi = 0; yi < 2; ++yi) {
        for (int xi = 0; xi < 6; ++xi) {
          int expected = xi < 4 ? in_buf(xi, yi, zi) + 2 : 1;
          ASSERT_EQ(out_pad_buf(xi, yi, zi), expected) << "no_checks=" << no_checks;
        }
      }
    }
  }
}

TEST(batched_memcpy, transitive_cannot_alias_folded_batch_dim) {
  constexpr int D0 = 4;
  constexpr int D1 = 2;
  constexpr int D = D0 * D1;
  constexpr int F = 4;

  node_context ctx;
  auto u = buffer_expr::make(ctx, "u", 2, sizeof(int));
  auto t = buffer_expr::make(ctx, "t", 2, sizeof(int));
  auto reshaped = buffer_expr::make(ctx, "reshaped", 3, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 3, sizeof(int));

  u->dim(0).bounds = {0, D - 1};
  u->dim(0).stride = sizeof(int);
  u->dim(0).fold_factor = dim::unfolded;
  u->dim(1).fold_factor = F;

  t->dim(0).bounds = {0, D - 1};
  t->dim(0).stride = sizeof(int);
  for (int i = 0; i < 2; ++i) t->dim(i).fold_factor = dim::unfolded;

  reshaped->dim(0).bounds = {0, D0 - 1};
  reshaped->dim(1).bounds = {0, D1 - 1};
  reshaped->dim(0).stride = sizeof(int);
  reshaped->dim(1).stride = sizeof(int) * D0;
  for (int i = 0; i < 3; ++i) reshaped->dim(i).fold_factor = dim::unfolded;

  var d(ctx, "d"), d0(ctx, "d0"), d1(ctx, "d1"), c(ctx, "c");
  func copy_t = func::make_copy({u, {point(d), point(c)}}, {t, {d, c}});

  call_stmt::attributes attrs;
  attrs.name = "memcpy";
  attrs.input_min_ranks = {1};
  attrs.output_min_ranks = {2};
  func reshape = func::make(
      [](const buffer<const int>& src, const buffer<int>& dst) -> index_t {
        for (index_t ci = dst.dim(2).min(); ci <= dst.dim(2).max(); ++ci) {
          for (int j = 0; j < D1; ++j) {
            for (int i = 0; i < D0; ++i) dst(i, j, ci) = src(j * D0 + i, ci);
          }
        }
        return 0;
      },
      {{t, {{0, D - 1}, point(c)}}}, {{reshaped, {d0, d1, c}}}, attrs);
  func consume = func::make(add_1<int>, {{reshaped, {point(d0), point(d1), point(c)}}}, {{out, {d0, d1, c}}});

  copy_t.compute_root();
  reshape.compute_root();

  pipeline p = build_pipeline(ctx, {u}, {out});

  std::vector<int> backing(D * F);
  for (int i = 0; i < static_cast<int>(backing.size()); ++i) backing[i] = i + 10;
  buffer<int, 2> u_buf;
  u_buf.raw_buffer::base = backing.data();
  u_buf.dims[0] = dim(0, D - 1, sizeof(int), dim::unfolded);
  u_buf.dims[1] = dim(1, 4, sizeof(int) * D, F);

  buffer<int, 3> out_buf({D0, D1, 4});
  out_buf.dims[2].set_bounds(1, 4);
  out_buf.allocate();

  const raw_buffer* inputs[] = {&u_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx));
  // T cannot alias folded U, so at least one allocation is required to unfold T.
  ASSERT_GE(eval_ctx.heap.allocs.size(), 1);
  for (int ci = 1; ci <= 4; ++ci) {
    for (int j = 0; j < D1; ++j) {
      for (int i = 0; i < D0; ++i) {
        ASSERT_EQ(out_buf(i, j, ci), backing[(ci % F) * D + j * D0 + i] + 1);
      }
    }
  }
}

TEST(batched_memcpy, transitive_cannot_alias_folded_inner_dim) {
  constexpr int D0 = 2;
  constexpr int D1 = 2;
  constexpr int F = 4;
  constexpr int C = 3;

  node_context ctx;
  auto u = buffer_expr::make(ctx, "u", 2, sizeof(int));
  auto t = buffer_expr::make(ctx, "t", 2, sizeof(int));
  auto reshaped = buffer_expr::make(ctx, "reshaped", 3, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 3, sizeof(int));

  u->dim(0).stride = sizeof(int);
  u->dim(0).fold_factor = F;
  u->dim(1).fold_factor = dim::unfolded;

  t->dim(0).bounds = {1, F};
  t->dim(0).stride = sizeof(int);
  for (int i = 0; i < 2; ++i) t->dim(i).fold_factor = dim::unfolded;

  reshaped->dim(0).bounds = {0, D0 - 1};
  reshaped->dim(1).bounds = {0, D1 - 1};
  reshaped->dim(0).stride = sizeof(int);
  reshaped->dim(1).stride = sizeof(int) * D0;
  for (int i = 0; i < 3; ++i) reshaped->dim(i).fold_factor = dim::unfolded;

  var d(ctx, "d"), d0(ctx, "d0"), d1(ctx, "d1"), c(ctx, "c");
  func copy_t = func::make_copy({u, {point(d), point(c)}}, {t, {d, c}});

  call_stmt::attributes attrs;
  attrs.name = "memcpy";
  attrs.input_min_ranks = {1};
  attrs.output_min_ranks = {2};
  func reshape = func::make(
      [](const buffer<const int>& src, const buffer<int>& dst) -> index_t {
        for (index_t ci = dst.dim(2).min(); ci <= dst.dim(2).max(); ++ci) {
          for (int j = 0; j < D1; ++j) {
            for (int i = 0; i < D0; ++i) dst(i, j, ci) = src(1 + j * D0 + i, ci);
          }
        }
        return 0;
      },
      {{t, {{1, F}, point(c)}}}, {{reshaped, {d0, d1, c}}}, attrs);
  func consume = func::make(add_1<int>, {{reshaped, {point(d0), point(d1), point(c)}}}, {{out, {d0, d1, c}}});

  copy_t.compute_root();
  reshape.compute_root();

  pipeline p = build_pipeline(ctx, {u}, {out});

  std::vector<int> backing(F * C);
  for (int i = 0; i < static_cast<int>(backing.size()); ++i) backing[i] = i + 100;
  buffer<int, 2> u_buf;
  u_buf.raw_buffer::base = backing.data();
  u_buf.dims[0] = dim(1, F, sizeof(int), F);
  u_buf.dims[1] = dim(0, C - 1, sizeof(int) * F, dim::unfolded);

  buffer<int, 3> out_buf({D0, D1, C});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&u_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx));
  ASSERT_GE(eval_ctx.heap.allocs.size(), 1);
  for (int ci = 0; ci < C; ++ci) {
    for (int j = 0; j < D1; ++j) {
      for (int i = 0; i < D0; ++i) {
        const int coord = 1 + j * D0 + i;
        ASSERT_EQ(out_buf(i, j, ci), backing[ci * F + (coord % F)] + 1);
      }
    }
  }
}

TEST(batched_memcpy, alias_in_place_cannot_alias_folded_buffer) {
  constexpr int D0 = 2;
  constexpr int D1 = 2;
  constexpr int D = D0 * D1;
  constexpr int F = 4;

  // Test both 1-hop (u folded -> op -> t -> memcpy -> reshaped) and 2-hop
  // (v folded -> op1 -> u -> op2 -> t -> memcpy -> reshaped), with folded batch dim [1, 4], F=4.
  for (bool two_hop : {false, true}) {
    node_context ctx;
    auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
    auto folded = buffer_expr::make(ctx, "folded", 2, sizeof(int));
    auto mid = buffer_expr::make(ctx, "mid", 2, sizeof(int));
    auto t = buffer_expr::make(ctx, "t", 2, sizeof(int));
    auto reshaped = buffer_expr::make(ctx, "reshaped", 3, sizeof(int));
    auto out = buffer_expr::make(ctx, "out", 3, sizeof(int));

    folded->dim(0).bounds = {0, D - 1};
    folded->dim(0).stride = sizeof(int);
    folded->dim(1).fold_factor = F;

    mid->dim(0).bounds = {0, D - 1};
    mid->dim(0).stride = sizeof(int);
    // Leave mid/t fold_factor as dim::unfolded (stripped to expr() by simplify before alias_copies).
    for (int i = 0; i < 2; ++i) {
      mid->dim(i).fold_factor = dim::unfolded;
      t->dim(i).fold_factor = dim::unfolded;
    }

    t->dim(0).bounds = {0, D - 1};
    t->dim(0).stride = sizeof(int);

    reshaped->dim(0).bounds = {0, D0 - 1};
    reshaped->dim(1).bounds = {0, D1 - 1};
    reshaped->dim(0).stride = sizeof(int);
    reshaped->dim(1).stride = sizeof(int) * D0;
    for (int i = 0; i < 3; ++i) reshaped->dim(i).fold_factor = dim::unfolded;

    var d(ctx, "d"), d0(ctx, "d0"), d1(ctx, "d1"), c(ctx, "c");
    func prod = func::make(add_1<int>, {{in, {point(d), point(c)}}}, {{folded, {d, c}}});

    call_stmt::attributes in_place_attrs;
    in_place_attrs.allow_in_place = 0x1;
    in_place_attrs.name = "add1";
    func op1, op2;
    if (two_hop) {
      op1 = func::make(add_1<int>, {{folded, {point(d), point(c)}}}, {{mid, {d, c}}}, in_place_attrs);
      op2 = func::make(add_1<int>, {{mid, {point(d), point(c)}}}, {{t, {d, c}}}, in_place_attrs);
      op1.compute_root();
    } else {
      op2 = func::make(add_1<int>, {{folded, {point(d), point(c)}}}, {{t, {d, c}}}, in_place_attrs);
    }

    call_stmt::attributes attrs;
    attrs.name = "memcpy";
    attrs.input_min_ranks = {1};
    attrs.output_min_ranks = {2};
    func reshape = func::make(
        [](const buffer<const int>& src, const buffer<int>& dst) -> index_t {
          for (index_t ci = dst.dim(2).min(); ci <= dst.dim(2).max(); ++ci) {
            for (int j = 0; j < D1; ++j) {
              for (int i = 0; i < D0; ++i) dst(i, j, ci) = src(j * D0 + i, ci);
            }
          }
          return 0;
        },
        {{t, {{0, D - 1}, point(c)}}}, {{reshaped, {d0, d1, c}}}, attrs);
    func consume = func::make(add_1<int>, {{reshaped, {point(d0), point(d1), point(c)}}}, {{out, {d0, d1, c}}});

    prod.compute_root();
    op2.compute_root();
    reshape.compute_root();

    pipeline p = build_pipeline(ctx, {in}, {out});

    buffer<int, 2> in_buf({D, 4});
    in_buf.dims[1].set_bounds(1, 4);
    init_random(in_buf);
    buffer<int, 3> out_buf({D0, D1, 4});
    out_buf.dims[2].set_bounds(1, 4);
    out_buf.allocate();

    const raw_buffer* inputs[] = {&in_buf};
    const raw_buffer* outputs[] = {&out_buf};
    test_context eval_ctx;
    ASSERT_EQ(0, p.evaluate(inputs, outputs, eval_ctx)) << "two_hop=" << two_hop;
    const int delta = two_hop ? 4 : 3;
    for (int ci = 1; ci <= 4; ++ci) {
      for (int j = 0; j < D1; ++j) {
        for (int i = 0; i < D0; ++i) {
          ASSERT_EQ(out_buf(i, j, ci), in_buf(j * D0 + i, ci) + delta) << "two_hop=" << two_hop;
        }
      }
    }
    // `folded` and unfolded `t` must remain distinct allocations (cannot alias `t` into `folded`).
    ASSERT_GE(eval_ctx.heap.allocs.size(), 2) << "two_hop=" << two_hop;
  }
}

}  // namespace slinky
