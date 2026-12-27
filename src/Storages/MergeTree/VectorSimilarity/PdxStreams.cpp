#include <Storages/MergeTree/VectorSimilarity/PdxStreams.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

namespace DB
{

WriteBufferStreamBuf::WriteBufferStreamBuf(WriteBuffer & out_)
    : out(out_)
{
}

std::streamsize WriteBufferStreamBuf::xsputn(const char * s, std::streamsize n)
{
    out.write(s, static_cast<size_t>(n));
    return n;
}

WriteBufferStreamBuf::int_type WriteBufferStreamBuf::overflow(int_type ch)
{
    if (!traits_type::eq_int_type(ch, traits_type::eof()))
        out.write(traits_type::to_char_type(ch));
    return traits_type::not_eof(ch);
}


ReadBufferStreamBuf::ReadBufferStreamBuf(ReadBuffer & in_, VectorWithMemoryTracking<char> prefix_)
    : in(in_)
    , prefix(std::move(prefix_))
    , reading_prefix(!prefix.empty())
{
    if (reading_prefix)
        setg(prefix.data(), prefix.data(), prefix.data() + prefix.size());
    else
        attachWindow();
}

ReadBufferStreamBuf::~ReadBufferStreamBuf()
{
    commit();
}

void ReadBufferStreamBuf::attachWindow()
{
    char * begin = in.position();
    char * end = in.buffer().end();
    setg(begin, begin, end);
}

void ReadBufferStreamBuf::commit()
{
    /// The get area is detached (null) while `ReadBuffer::next` runs, so that a stale window is never committed
    /// if `next` throws.
    if (gptr() && !reading_prefix)
        in.position() = gptr();
}

ReadBufferStreamBuf::int_type ReadBufferStreamBuf::underflow()
{
    if (gptr() < egptr())
        return traits_type::to_int_type(*gptr());

    if (reading_prefix)
    {
        reading_prefix = false;
        attachWindow();
        if (gptr() < egptr())
            return traits_type::to_int_type(*gptr());
    }

    /// Everything in the window is consumed; hand it back to the ReadBuffer (`next` requires no pending data).
    commit();
    setg(nullptr, nullptr, nullptr);

    const bool has_more = in.next();
    attachWindow();

    if (!has_more || gptr() == egptr())
        return traits_type::eof();
    return traits_type::to_int_type(*gptr());
}

std::streamsize ReadBufferStreamBuf::xsgetn(char * s, std::streamsize n)
{
    std::streamsize copied = 0;
    while (copied < n)
    {
        if (gptr() == egptr() && traits_type::eq_int_type(underflow(), traits_type::eof()))
            break;

        /// `gbump` takes an int; a window is never that large, but stay correct anyway.
        const std::streamsize chunk = std::min({n - copied, static_cast<std::streamsize>(egptr() - gptr()), static_cast<std::streamsize>(std::numeric_limits<int>::max())});
        std::memcpy(s + copied, gptr(), static_cast<size_t>(chunk));
        gbump(static_cast<int>(chunk));
        copied += chunk;
    }
    return copied;
}

}
